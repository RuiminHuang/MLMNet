"""红外小目标分割的评测指标。

包含四个累积式指标类（先逐 batch update，最后 get 汇总）与一个
汇总函数 summarize_metrics：
- mIoUMetric: 像素级整体 IoU（全数据集累积交/并集）；
- nIoUMetric: 样本级归一化 IoU（逐样本 IoU 取平均）；
- PdFaMetric: 目标级检测概率 PD / 像素级虚警率 FA（连通域质心匹配）；
- ROCMetric: 多阈值 TP/FP 率曲线（供 AUC 与 F-score 计算）。

约定：所有指标的 pred 输入均为未过 sigmoid 的 logits，默认阈值 0
（等价于 sigmoid(pred) > 0.5）；mask 为 {0,1} 二值张量。
train.py 的验证与 test.py 的独立测试共用本模块。
"""
from typing import Tuple

import numpy as np
import torch
from skimage import measure
from sklearn.metrics import auc

# PdFa 指标中预测连通域与真值目标的质心匹配距离上限（像素）
CENTROID_MATCH_MAX_DISTANCE = 3


def summarize_metrics(miou_metric: 'mIoUMetric', niou_metric: 'nIoUMetric',
                      pdfa_metric: 'PdFaMetric', roc_metric: 'ROCMetric', bins: int) -> dict:
    """汇总验证/测试阶段四个指标的最终结果。

    此前 train.py 与 test.py 各自维护一份相同的汇总代码，现集中于此。

    Args:
        miou_metric/niou_metric/pdfa_metric/roc_metric: 已完成 update 的指标对象。
        bins: ROC 指标的分箱数，用于定位 0.5 阈值所在的 bin。

    Returns:
        dict: mIoU/nIoU/PD/FA、ROC 曲线数组、AUC，以及 0.5 阈值处
        （索引 (bins+1)//2，即 threshold=0.5）的各项取值（键带 _05 后缀）。
    """
    _, mIoU = miou_metric.get()
    nIoU, _ = niou_metric.get()
    FA, PD = pdfa_metric.get()
    tp_rates, fp_rates, recall, precision, f_score = roc_metric.get()
    mid = (bins + 1) // 2  # 阈值 0.5 对应的 bin 索引（threshold = bin/bins）
    return {
        'mIoU': mIoU, 'nIoU': nIoU, 'PD': PD, 'FA': FA,
        'tp_rates': tp_rates, 'fp_rates': fp_rates,
        'recall': recall, 'precision': precision, 'f_score': f_score,
        'AUC': auc(fp_rates, tp_rates),
        'tp_rate_05': tp_rates[mid], 'fp_rate_05': fp_rates[mid],
        'precision_05': precision[mid], 'recall_05': recall[mid],
        'f_score_05': f_score[mid],
    }


class mIoUMetric:
    """整体 mIoU 指标：跨全部样本累积交/并集后求 IoU。

    输入 pred 为 logits，阈值 0 等价于 sigmoid(pred) > 0.5。
    get() 返回 (像素准确率, mIoU)。
    """

    def __init__(self, threshold: float = 0):
        """Args: threshold: logits 的二值化阈值（0 等价于概率 0.5）。"""
        self.threshold = threshold
        self.reset()

    def update(self, pred: torch.Tensor, mask: torch.Tensor) -> None:
        """累积一个 batch 的像素命中与交/并集统计。shape 见对应静态方法。"""
        correct, labeled = self.batch_pix_accuracy(pred, mask, self.threshold)
        inter, union = self.batch_intersection_union(pred, mask, self.threshold)
        self.total_correct += correct
        self.total_label += labeled
        self.total_inter += inter
        self.total_union += union

    def get(self) -> tuple:
        """汇总累积统计。np.spacing(1) 是最小正浮点增量，防止除零。

        Returns:
            (pix_acc, mIoU)：正类像素准确率、整体 IoU。
        """
        pix_acc = 1.0 * self.total_correct / (np.spacing(1) + self.total_label)
        IoU = 1.0 * self.total_inter / (np.spacing(1) + self.total_union)
        mIoU = IoU.mean()
        return pix_acc, mIoU

    def reset(self) -> None:
        """清零全部累积统计（每轮评测开始时调用）。"""
        self.total_inter = 0
        self.total_union = 0
        self.total_correct = 0
        self.total_label = 0

    @staticmethod
    def batch_pix_accuracy(pred: torch.Tensor, mask: torch.Tensor,
                           threshold: float) -> Tuple[torch.Tensor, torch.Tensor]:
        """统计一个 batch 的正类像素命中数与正类像素总数。

        Args:
            pred: 预测 logits，(B, 1, H, W)。
            mask: 二值标签，(B, 1, H, W) 或 (B, H, W)（自动补通道维）。
            threshold: 二值化阈值（对 logits）。

        Returns:
            (pixel_correct, pixel_labeled)：正类中预测正确的像素数、
            正类像素总数（均为 0 维张量）。

        Raises:
            ValueError: mask 维度不是 3 或 4。
        """
        if len(mask.shape) == 3:
            # (B, H, W) -> (B, 1, H, W)，与 pred 对齐
            mask = np.expand_dims(mask.float(), axis=1)
        elif len(mask.shape) == 4:
            mask = mask.float()
        else:
            raise ValueError('Unknown mask dimension.')

        assert pred.shape == mask.shape, "The shapes of prediction and mask don't match."
        predict = (pred > threshold).float()  # 阈值 0 等价于 sigmoid(pred) > 0.5
        pixel_labeled = (mask > 0).float().sum()
        pixel_correct = (((predict == mask).float()) * ((mask > 0).float())).sum()
        assert pixel_correct <= pixel_labeled, 'Correct area should be smaller than labeled.'
        return pixel_correct, pixel_labeled

    @staticmethod
    def batch_intersection_union(pred: torch.Tensor, mask: torch.Tensor,
                                 threshold: float) -> Tuple[np.ndarray, np.ndarray]:
        """统计一个 batch 的正类交集/并集像素数。

        直方图技巧：np.histogram(x, bins=1, range=(1, 1)) 只统计
        值恰为 1 的元素个数，等价于对二值图求正类像素数。

        Args:
            pred: 预测 logits，(B, 1, H, W)。
            mask: 二值标签，(B, 1, H, W) 或 (B, H, W)。
            threshold: 二值化阈值（对 logits）。

        Returns:
            (area_inter, area_union)：正类交集/并集像素数
            （各为长度 1 的 ndarray）。

        Raises:
            ValueError: mask 维度不是 3 或 4。
        """
        hist_min = 1
        hist_max = 1
        hist_bins = 1
        predict = (pred > threshold).float()  # 阈值 0 等价于 sigmoid(pred) > 0.5
        if len(mask.shape) == 3:
            # (B, H, W) -> (B, 1, H, W)，与 pred 对齐
            mask = np.expand_dims(mask.float(), axis=1)
        elif len(mask.shape) == 4:
            mask = mask.float()
        else:
            raise ValueError('Unknown mask dimension.')
        # 预测为正且与标签一致的像素，即 TP 图
        intersection = predict * ((predict == mask).float())

        area_inter, _ = np.histogram(intersection.cpu(), bins=hist_bins, range=(hist_min, hist_max))
        area_pred, _ = np.histogram(predict.cpu(), bins=hist_bins, range=(hist_min, hist_max))
        area_mask, _ = np.histogram(mask.cpu(), bins=hist_bins, range=(hist_min, hist_max))
        area_union = area_pred + area_mask - area_inter

        assert (area_inter <= area_union).all(), 'Error: intersection area should be smaller than union area.'
        return area_inter, area_union


class nIoUMetric:
    """归一化 IoU 指标：逐样本计算 IoU 再取平均（与 mIoU 的区别在于
    先按样本归一，小目标样本不会被大目标样本淹没）。

    get() 返回 (nIoU, 检测率 DR=IoU>0.5 的样本比例)。
    """

    def __init__(self, threshold: float = 0):
        """Args: threshold: logits 的二值化阈值（0 等价于概率 0.5）。"""
        self.threshold = threshold
        self.reset()

    def update(self, pred: torch.Tensor, mask: torch.Tensor) -> None:
        """把本 batch 逐样本的交/并集追加到累积数组。shape 见静态方法。"""
        inter_arr, union_arr = self.batch_intersection_union(pred, mask, self.threshold)
        self.total_inter = np.append(self.total_inter, inter_arr)
        self.total_union = np.append(self.total_union, union_arr)

    def get(self) -> tuple:
        """返回 (nIoU, DR)：逐样本 IoU 均值、IoU>0.5 的样本比例。"""
        IoU = 1.0 * self.total_inter / (np.spacing(1) + self.total_union)
        nIoU = IoU.mean()
        Detect = np.where(IoU > 0.5, 1, 0)
        DR = Detect.mean()
        return nIoU, DR

    def reset(self) -> None:
        """清空逐样本累积数组（每轮评测开始时调用）。"""
        self.total_inter = np.array([])
        self.total_union = np.array([])

    @staticmethod
    def batch_intersection_union(pred: torch.Tensor, mask: torch.Tensor,
                                 threshold: float) -> Tuple[np.ndarray, np.ndarray]:
        """逐样本统计正类交集/并集像素数（与 mIoU 版本的区别：不跨样本求和）。

        Args:
            pred: 预测 logits，(B, 1, H, W)。
            mask: 二值标签，(B, 1, H, W) 或 (B, H, W)。
            threshold: 二值化阈值（对 logits）。

        Returns:
            (area_inter_arr, area_union_arr)：各为长度 B 的 ndarray，
            第 i 个元素是第 i 个样本的交集/并集像素数。

        Raises:
            ValueError: mask 维度不是 3 或 4。
        """
        hist_min = 1
        hist_max = 1
        hist_bins = 1
        predict = (pred > threshold).float()  # 阈值 0 等价于 sigmoid(pred) > 0.5
        if len(mask.shape) == 3:
            # (B, H, W) -> (B, 1, H, W)，与 pred 对齐
            mask = np.expand_dims(mask.float(), axis=1)
        elif len(mask.shape) == 4:
            mask = mask.float()
        else:
            raise ValueError('Unknown mask dimension.')
        intersection = predict * ((predict == mask).float())

        num_sample = intersection.shape[0]
        area_inter_arr = np.zeros(num_sample)
        area_pred_arr = np.zeros(num_sample)
        area_mask_arr = np.zeros(num_sample)
        area_union_arr = np.zeros(num_sample)

        for sample_idx in range(num_sample):
            area_inter, _ = np.histogram(intersection[sample_idx].cpu(), bins=hist_bins, range=(hist_min, hist_max))
            area_inter_arr[sample_idx] = area_inter
            area_pred, _ = np.histogram(predict[sample_idx].cpu(), bins=hist_bins, range=(hist_min, hist_max))
            area_pred_arr[sample_idx] = area_pred
            area_mask, _ = np.histogram(mask[sample_idx].cpu(), bins=hist_bins, range=(hist_min, hist_max))
            area_mask_arr[sample_idx] = area_mask
            area_union = area_pred + area_mask - area_inter
            area_union_arr[sample_idx] = area_union

            assert (area_inter <= area_union).all(), 'Error: intersection area should be smaller than union area.'
        return area_inter_arr, area_union_arr


class PdFaMetric:
    """目标级检测概率/虚警率指标（仅支持 batch_size=1）。

    以连通域为目标单位：预测连通域质心与真值目标质心距离小于
    CENTROID_MATCH_MAX_DISTANCE 记为命中。
    get() 返回 (FA=未命中预测像素/总像素, PD=命中目标数/总目标数)。
    """

    def __init__(self, threshold: float = 0):
        """Args: threshold: logits 的二值化阈值（0 等价于概率 0.5）。"""
        self.threshold = threshold
        self.reset()

    @staticmethod
    def _extract_regions(binary_map: np.ndarray) -> list:
        """8 连通域提取（connectivity=2），返回各连通域的 regionprops
        （含质心与面积）。"""
        label_map = measure.label(binary_map, connectivity=2)
        return measure.regionprops(label_map)

    @staticmethod
    def _match_pred_to_targets(gt_regions: list, pred_regions: list) -> list:
        """贪心质心匹配：每个真值目标取第一个距离达标的预测连通域。

        命中后从 pred_regions 中删除该预测域（原地修改），防止一个
        预测域匹配多个真值目标。

        Returns:
            命中的预测连通域面积列表（长度即命中目标数）。
        """
        matched_pred_areas = []
        for i in range(len(gt_regions)):
            gt_centroid = np.array(list(gt_regions[i].centroid))
            for m in range(len(pred_regions)):
                pred_centroid = np.array(list(pred_regions[m].centroid))
                distance = np.linalg.norm(pred_centroid - gt_centroid)
                pred_area = np.array(pred_regions[m].area)
                if distance < CENTROID_MATCH_MAX_DISTANCE:
                    matched_pred_areas.append(pred_area)
                    del pred_regions[m]
                    break
        return matched_pred_areas

    def update(self, pred: torch.Tensor, mask: torch.Tensor) -> None:
        """累积一个样本的目标级匹配统计（仅支持 batch_size=1）。

        算法：8 连通域提取预测/真值目标 → 贪心质心匹配（每个真值目标
        取第一个距离小于阈值的预测连通域）→ 未匹配预测连通域的面积
        计为虚警像素。

        Args:
            pred: 预测 logits，(1, 1, H, W)。
            mask: 二值标签，(1, 1, H, W)。
        """
        h, w = pred.shape[2], pred.shape[3]
        self.all_pixels += (h * w)
        predict = np.array((pred > self.threshold).cpu()).astype('int64')  # 阈值 0 等价于 sigmoid > 0.5
        predict = np.reshape(predict, (h, w))  # (1, 1, H, W) -> (H, W)
        mask = np.array(mask.cpu()).astype('int64')
        mask = np.reshape(mask, (h, w))  # (1, 1, H, W) -> (H, W)

        pred_regions = self._extract_regions(predict)
        gt_regions = self._extract_regions(mask)

        self.all_targets += len(gt_regions)
        pred_areas = [np.array(region.area) for region in pred_regions]

        matched_pred_areas = self._match_pred_to_targets(gt_regions, pred_regions)

        # 未匹配上任何目标的预测连通域，其像素全部计为虚警
        unmatched_pred_areas = [x for x in pred_areas if x not in matched_pred_areas]
        self.mismatch_pixels += np.sum(unmatched_pred_areas)
        self.match_targets += len(matched_pred_areas)

    def get(self) -> tuple:
        """返回 (FA, PD)：虚警像素占比、命中目标数占比。"""
        final_FA = self.mismatch_pixels / self.all_pixels
        final_PD = self.match_targets / self.all_targets
        return final_FA, final_PD

    def reset(self) -> None:
        """清零全部累积统计（每轮评测开始时调用）。"""
        self.mismatch_pixels = 0
        self.all_pixels = 0
        self.match_targets = 0
        self.all_targets = 0


class ROCMetric:
    """ROC 指标：在 bins+1 个等间隔 sigmoid 阈值上累积 TP/FP/TN/FN。

    get() 返回 (tp_rates, fp_rates, recall, precision, f_score)，
    每项均为长度 bins+1 的数组（索引 i 对应阈值 i/bins）。
    """

    def __init__(self, bins: int = 10):
        """Args: bins: 阈值分箱数，产生 bins+1 个等间隔概率阈值。"""
        self.bins = bins
        self.reset()

    def update(self, pred: torch.Tensor, mask: torch.Tensor) -> None:
        """在 bins+1 个等间隔阈值上累积混淆矩阵计数。

        注意：此处先做 sigmoid（其他指标直接用 logits），因为阈值
        取 [0, 1] 等分点（第 i 个 bin 对应阈值 i/bins）。

        Args:
            pred: 预测 logits，(B, 1, H, W)。
            mask: 二值标签，(B, 1, H, W)。
        """
        pred = torch.sigmoid(pred)
        for iBin in range(self.bins + 1):
            threshold = (iBin + 0.0) / self.bins
            i_tp, i_pos, i_fp, i_neg, i_class_pos = self.cal_tp_pos_fp_neg(pred, mask, threshold)
            self.tp_arr[iBin] += i_tp
            self.pos_arr[iBin] += i_pos
            self.fp_arr[iBin] += i_fp
            self.neg_arr[iBin] += i_neg
            self.class_pos[iBin] += i_class_pos

    def get(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """返回 5 个长度 bins+1 的数组，含义见类 docstring。"""
        tp_rates = self.tp_arr / (self.pos_arr + np.spacing(1))
        fp_rates = self.fp_arr / (self.neg_arr + np.spacing(1))
        recall = self.tp_arr / (self.pos_arr + np.spacing(1))
        precision = self.tp_arr / (self.class_pos + np.spacing(1))
        f_score = 2 * precision * recall / (precision + recall + np.spacing(1))
        return tp_rates, fp_rates, recall, precision, f_score

    def reset(self) -> None:
        """清零各阈值下的混淆矩阵计数（每轮评测开始时调用）。"""
        self.tp_arr = np.zeros(self.bins + 1)
        self.pos_arr = np.zeros(self.bins + 1)
        self.fp_arr = np.zeros(self.bins + 1)
        self.neg_arr = np.zeros(self.bins + 1)
        self.class_pos = np.zeros(self.bins + 1)

    @staticmethod
    def cal_tp_pos_fp_neg(pred: torch.Tensor, mask: torch.Tensor, threshold: float) -> tuple:
        """在单个阈值下统计混淆矩阵各项。

        Args:
            pred: 已过 sigmoid 的概率图，(B, 1, H, W)。
            mask: 二值标签，(B, 1, H, W) 或 (B, H, W)。
            threshold: [0, 1] 内的概率阈值。

        Returns:
            (tp, pos, fp, neg, class_pos)：真正例数、正类总数 (tp+fn)、
            假正例数、负类总数 (fp+tn)、预测正类总数 (tp+fp)。

        Raises:
            ValueError: mask 维度不是 3 或 4。
        """
        predict = (pred > threshold).float()
        if len(mask.shape) == 3:
            # (B, H, W) -> (B, 1, H, W)，与 pred 对齐
            mask = np.expand_dims(mask.float(), axis=1)
        elif len(mask.shape) == 4:
            mask = mask.float()
        else:
            raise ValueError('Unknown mask dimension.')

        intersection = predict * ((predict == mask).float())
        tp = intersection.sum()
        fp = (predict * ((predict != mask).float())).sum()
        tn = ((1 - predict) * ((predict == mask).float())).sum()
        fn = (((predict != mask).float()) * (1 - predict)).sum()
        pos = tp + fn
        neg = fp + tn
        class_pos = tp + fp
        return tp, pos, fp, neg, class_pos