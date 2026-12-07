"""独立测试入口：加载训练好的 checkpoint 在测试集上评测并导出结果。

启动方式（完整命令见 script/test.md）：
    python test.py --config configs/test_MLMNet_MIST.yaml \\
        --gpu_ids 0 --DataParallel False

与训练期验证（train.py Trainer.validation）的差异：
- ROC 分箱更细（bins=200 vs 10），曲线/AUC 更精确；
- 统计纯推理耗时并输出 FPS；
- 结果以 .mat 格式保存到 exp_root（供 MATLAB 绘图/对比）；
- 依次评测 'all' 与 'hard' 两个子集。
"""
import os
import time
from argparse import ArgumentParser, Namespace

import torch
import torch.nn as nn
import yaml
from scipy.io import savemat
from tqdm import tqdm

from datasets import DataLoaderX, build_dataset
from metrics import PdFaMetric, ROCMetric, mIoUMetric, nIoUMetric, summarize_metrics
from models import build_model, run_model
from utils import (
    get_sequence_name,
    init_env,
    make_dir,
    ordered_yaml,
    parse_bool,
    reset_model_memory,
    save_pred_visualization,
    set_seed,
    unpack_batch,
)


def parse_args() -> Namespace:
    """解析命令行参数（config 路径、随机种子、设备与 DataParallel 开关）。"""

    parser = ArgumentParser(description='Implement of Multi-Frame')

    parser.add_argument('--config', type=str,
                        default='./configs/test_MLMNet_MIST.yaml',
                        help='path to config file')
    # parser.add_argument('--config', type=str,
    #                     default='./configs/test_MLMNet_NUDTMIRSDT.yaml',
    #                     help='path to config file')
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument('--device', type=str, default='cuda', help='device (use cuda or cpu)')
    parser.add_argument('--DataParallel', default=True, help='use DataParallel or not')
    parser.add_argument('--gpu_ids', type=str, default='0', help='the ids of gpus')

    return parser.parse_args()


class Tester(object):
    """独立测试器：加载 checkpoint，在测试集上评测指标、FPS 并导出 .mat。

    与训练期验证的差异：ROC 分箱更细（bins=200）、统计推理耗时、
    结果保存为 <split>_metrics.mat。
    """

    def __init__(self, args: Namespace):
        """按 配置 -> 数据 -> 设备 -> 模型 -> 指标 的顺序构建测试组件。

        Args:
            args: parse_args 的解析结果。
        """
        # 读取 YAML 配置（保持键序，见 utils.yaml_configs.ordered_yaml）
        with open(args.config, mode='r') as f:
            self.cfg = yaml.load(f, Loader=ordered_yaml()[0])

        # 测试数据集：'all' 全集与 'hard' 困难子集
        self.val_dataset, self.val_hard_dataset = build_dataset(self.cfg['dataset'], mode='val')

        self.val_loader = DataLoaderX(self.val_dataset, batch_size=1,
                                      num_workers=self.cfg['test']['num_workers'], pin_memory=True)
        self.val_hard_loader = DataLoaderX(self.val_hard_dataset, batch_size=1,
                                           num_workers=self.cfg['test']['num_workers'], pin_memory=True)

        # 推理设备
        self.device = torch.device(args.device if torch.cuda.is_available() else 'cpu')


        # 构建模型并加载 checkpoint
        self.model, self.model_name = build_model(self.cfg['model']['network'])

        checkpoint = torch.load(self.cfg['test']['checkpoint'], map_location='cpu')
        # 兼容两种格式：完整训练 checkpoint（含 'model' 键）或裸 state_dict
        if isinstance(checkpoint, dict) and 'model' in checkpoint:
            checkpoint_state = checkpoint['model']
        else:
            checkpoint_state = checkpoint
        # checkpoint 保存的是未包裹模型的权重（见 train.py save_model），须在包裹 DataParallel 前加载
        self.model.load_state_dict(checkpoint_state)
        use_data_parallel = parse_bool(args.DataParallel)
        use_long_temporal_memory = bool(self.cfg['model']['network'].get('use_long_temporal_memory', False))
        if use_long_temporal_memory and use_data_parallel:
            print('Long-term memory uses stateful cache; DataParallel is disabled for standalone testing.')
            use_data_parallel = False
        if use_data_parallel:
            self.model = nn.DataParallel(self.model)
        self.model = self.model.to(self.device)


        # metric：ROC 分箱比训练期验证（10）更细，曲线与 AUC 更精确
        self.mIoU_metric = mIoUMetric()
        self.nIoU_metric = nIoUMetric()
        self.PdFa_metric = PdFaMetric()
        self.bins = 200  # 常用取值：10（粗，同训练期）或 200（细）
        self.ROC_metric = ROCMetric(bins=self.bins)


        # 预测掩码可视化的输出目录
        self.pred_vis_dir = os.path.join(self.cfg['test']['exp_root'], 'pred_vis')
        make_dir(self.pred_vis_dir)        


    def _reset_metrics(self) -> None:
        """重置各项指标的累积状态（每轮评测开始时调用）。"""
        self.mIoU_metric.reset()
        self.nIoU_metric.reset()
        self.PdFa_metric.reset()
        self.ROC_metric.reset()

    def _update_metrics(self, pred: torch.Tensor, mask: torch.Tensor) -> None:
        """用一个 batch 的预测/标签更新全部指标。"""
        self.mIoU_metric.update(pred, mask)
        self.nIoU_metric.update(pred, mask)
        self.PdFa_metric.update(pred, mask)
        self.ROC_metric.update(pred, mask)

    def _report_results(self, split: str, summary: dict, fps: float) -> None:
        """打印本次评测结果并以 .mat 格式保存（供 MATLAB 绘图/对比）。"""
        message = f'\n[{split}]'
        message += f"[mIoU:{summary['mIoU']:.5f}][nIoU:{summary['nIoU']:.5f}]"
        message += f"[PD:{summary['PD']:.5f}][FA:{summary['FA']:.5e}]"
        message += f"[tp_rate:{summary['tp_rate_05']:.5f}][fp_rate:{summary['fp_rate_05']:.5f}][AUC:{summary['AUC']:.5f}]"
        message += f"[precision:{summary['precision_05']:.5f}][recall:{summary['recall_05']:.5f}][f_score:{summary['f_score_05']:.5f}]"
        message += f'[FPS:{fps:.5f}]'
        print(message)

        save_dict = {'mIoU': summary['mIoU'], 'nIoU': summary['nIoU'],
                     'PD': summary['PD'], 'FA': summary['FA'],
                     'tp_rates': summary['tp_rates'], 'fp_rates': summary['fp_rates'], 'AUC': summary['AUC'],
                     'tp_rates_05': summary['tp_rate_05'], 'fp_rates_05': summary['fp_rate_05'],
                     'precision': summary['precision'], 'recall': summary['recall'], 'f_score': summary['f_score'],
                     'precision_05': summary['precision_05'], 'recall_05': summary['recall_05'],
                     'f_score_05': summary['f_score_05'],
                     'FPS': fps}
        savemat(os.path.join(self.cfg['test']['exp_root'], f'{split}_metrics.mat'), save_dict)

    def testing(self, split: str = 'all') -> None:
        """在指定测试子集上完成一轮评测。

        Args:
            split: 'all'（全部序列，含可视化保存）或 'hard'（困难子集）。

        注意：按序列顺序逐帧推理，序列切换时清空长时序记忆库。
        """
        self.model.eval()

        self._reset_metrics()

        # 累计推理耗时（仅模型前向，供 FPS 统计）
        total_infer_time = 0

        if split == 'all':
            val_loader = self.val_loader
        elif split == 'hard':
            val_loader = self.val_hard_loader
        else:
            raise ValueError(f"Invalid split '{split}'. It must be 'all' or 'hard'.")

        reset_model_memory(self.model)
        last_seq = None
        num_batches = 0

        with torch.no_grad():
            for data in tqdm(val_loader):
                frames, mask, h, w, name, _ = unpack_batch(data)
                cur_seq = get_sequence_name(name)
                if last_seq is not None and cur_seq != last_seq:
                    reset_model_memory(self.model)
                last_seq = cur_seq

                frames, mask = frames.to(self.device), mask.to(self.device)

                # 只对模型前向计时（数据加载/指标计算不计入 FPS）
                iter_start_time = time.time()
                preds = run_model(self.model, self.model_name, frames)
                iter_end_time = time.time()

                # 累加本次前向耗时
                total_infer_time += (iter_end_time - iter_start_time)
                num_batches += 1

                if not isinstance(preds, (list, tuple)):
                    preds = [preds]
                pred = preds[0]  # 注意：深监督时多个预测头的顺序，取 0 还是 -1 须与模型输出约定一致
                # 裁掉 padding，恢复原始图像尺寸
                pred = pred[:, :, :h, :w]
                mask = mask[:, :, :h, :w]

                self._update_metrics(pred, mask)

                # 保存预测掩码可视化（仅 'all' 子集）
                if split == 'all':
                    save_pred_visualization(pred, name, self.pred_vis_dir)


        # 空 loader 保护：数据集路径/split 配置错误时给出明确报错，
        # 而非后续 FPS 计算的除零错误
        if num_batches == 0:
            raise RuntimeError(
                f"No samples in split '{split}'. Check the dataset root and split files in the config.")

        # 汇总各项指标
        summary = summarize_metrics(self.mIoU_metric, self.nIoU_metric,
                                    self.PdFa_metric, self.ROC_metric, self.bins)

        # 计算 FPS（batch_size=1，batch 数即帧数）
        fps = num_batches / total_infer_time

        self._report_results(split, summary, fps)


if __name__ == '__main__':

    args = parse_args()

    init_env(args.gpu_ids)

    set_seed(args.seed)

    tester = Tester(args)

    tester.testing(split='all')

    tester.testing(split='hard')
