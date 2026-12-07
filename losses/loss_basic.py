"""基础分割损失：SoftIoU / Dice / BCE / L1。

四个损失的 forward 签名统一为 (pred, mask)，由 losses.build_loss
按配置实例化后在训练循环中调用；除 L1Loss 外输入 pred 均为未过
sigmoid 的 logits（各类内部自行 sigmoid）。
"""
import torch
import torch.nn as nn


class SoftIoULoss(nn.Module):
    """软 IoU 损失：1 - IoU(sigmoid(pred), mask)。

    Args:
        smooth: 分子分母同加的平滑项，防止空目标（分母为 0）时除零，
            默认 1。
        reduction: 'mean'（batch 内取平均）或 'sum'（求和）。
    """

    def __init__(self, smooth: float = 1, reduction: str = 'mean'):
        super(SoftIoULoss, self).__init__()
        self.smooth = smooth
        self.reduction = reduction

    def forward(self, pred: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """计算软 IoU 损失。

        Args:
            pred: 预测 logits，(B, 1, H, W)。
            mask: 二值标签，(B, 1, H, W)。

        Returns:
            标量损失张量。

        Raises:
            NotImplementedError: reduction 不是 'mean'/'sum'。
        """
        pred = torch.sigmoid(pred)
        # 软交集：概率图与二值 mask 的逐像素乘积
        intersection = pred * mask
        # 逐样本对 (C, H, W) 求和 -> (B,)
        intersection_sum = torch.sum(intersection, dim=(1, 2, 3))
        pred_sum = torch.sum(pred, dim=(1, 2, 3))
        mask_sum = torch.sum(mask, dim=(1, 2, 3))
        iou = (intersection_sum + self.smooth) / (pred_sum + mask_sum - intersection_sum + self.smooth)
        if self.reduction == 'mean':
            return 1 - iou.mean()
        elif self.reduction == 'sum':
            return 1 - iou.sum()
        else:
            raise NotImplementedError(f'reduction type {self.reduction} not implemented')


class DiceLoss(nn.Module):
    """Dice 损失：1 - 2|X∩Y|/(|X|+|Y|)，对小目标类别不平衡较稳健。

    Args:
        reduction: 'mean'（batch 内取平均）或 'sum'（求和）。
    """

    def __init__(self, reduction: str = 'mean'):
        super(DiceLoss, self).__init__()
        self.reduction = reduction
        self.eps = 1e-6

    def forward(self, pred: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """计算 Dice 损失。

        Args:
            pred: 预测 logits，(B, 1, H, W)。
            mask: 二值标签，(B, 1, H, W)。

        Returns:
            标量损失张量。

        Raises:
            NotImplementedError: reduction 不是 'mean'/'sum'。
        """
        pred = torch.sigmoid(pred)
        # 逐样本对 (C, H, W) 求和 -> (B,)
        intersection = torch.sum(pred * mask, dim=(1, 2, 3))
        total_sum = torch.sum((pred + mask), dim=(1, 2, 3))
        dice = 2 * intersection / (total_sum + self.eps)
        if self.reduction == 'mean':
            return 1 - dice.mean()
        elif self.reduction == 'sum':
            return 1 - dice.sum()
        else:
            raise NotImplementedError(f'reduction type {self.reduction} not implemented')


class BceLoss(nn.Module):
    """带 logits 的二值交叉熵（BCEWithLogitsLoss 内部做 sigmoid）。

    Args:
        reduction: 归约方式，透传给 nn.BCEWithLogitsLoss。
    """

    def __init__(self, reduction: str = 'mean'):
        super(BceLoss, self).__init__()
        self.reduction = reduction

    def forward(self, pred: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """计算二值交叉熵。

        Args:
            pred: 预测 logits，(B, 1, H, W)。
            mask: 二值标签，(B, 1, H, W)。

        Returns:
            标量损失张量。
        """
        loss_fn = nn.BCEWithLogitsLoss(reduction=self.reduction)
        return loss_fn(pred, mask)


class L1Loss(nn.Module):
    """L1 损失（注意：不做 sigmoid，输入语义由调用方决定）。

    Args:
        reduction: 归约方式，透传给 nn.L1Loss。
    """

    def __init__(self, reduction: str = 'mean'):
        super(L1Loss, self).__init__()
        self.reduction = reduction

    def forward(self, pred: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """计算 L1 损失。

        Args:
            pred: 预测张量，(B, 1, H, W)；本类不做 sigmoid。
            mask: 目标张量，(B, 1, H, W)。

        Returns:
            标量损失张量。
        """
        loss_fn = nn.L1Loss(reduction=self.reduction)
        return loss_fn(pred, mask)
