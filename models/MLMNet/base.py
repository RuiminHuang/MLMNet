"""MLMNet 的基础构件：卷积块、注意力模块与多层级编码器。

包含：
- make_layer: 把若干基础块串成 nn.Sequential 的工具函数；
- ChannelAttention / SpatialAttention / CBAM: 通道-空间注意力
  （CBAM，Convolutional Block Attention Module），在解码器中用作
  调制器（modulator）；
- ResBlock: 带可选投影捷径的基础残差块；
- ResNet: 4 级下采样编码器，输出多尺度特征供 STB/解码器使用。

由 model_MLMNet.py 显式导入使用（CBAM/ResBlock/ResNet/make_layer）。
"""
from typing import Tuple

import torch
import torch.nn as nn


def make_layer(block, in_channels: int, out_channels: int, num_blocks: int = 1) -> nn.Sequential:
    """把 num_blocks 个基础块串联为一个 nn.Sequential。

    第一个块负责 in_channels -> out_channels 的通道变换，
    其余块保持 out_channels 不变。

    Args:
        block: 基础块类（构造签名为 block(in_channels, out_channels)）。
        in_channels: 输入通道数。
        out_channels: 输出通道数。
        num_blocks: 串联块数，默认 1。

    Returns:
        nn.Sequential 模块。
    """
    layers = [block(in_channels, out_channels)]
    for _ in range(num_blocks - 1):
        layers.append(block(out_channels, out_channels))

    return nn.Sequential(*layers)


class ChannelAttention(nn.Module):
    """CBAM 的通道注意力：平均池化与最大池化双分支共享 MLP。

    Args:
        in_planes: 输入通道数。
        ratio: MLP 中间层的通道压缩比，默认 16。

    forward 输入 (B, C, H, W)，输出 (B, C, 1, 1) 的通道权重。
    """

    def __init__(self, in_planes: int, ratio: int = 16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 两个池化分支共享同一组 MLP 权重（fc1/fc2），逐元素相加后过 sigmoid
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out

        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    """CBAM 的空间注意力：通道维的均值/最大图拼接后卷积出空间权重。

    Args:
        kernel_size: 卷积核尺寸，仅支持 3 或 7（对应 padding 1/3）。

    forward 输入 (B, C, H, W)，输出 (B, 1, H, W) 的空间权重。

    Raises:
        AssertionError: kernel_size 不是 3 或 7。
    """

    def __init__(self, kernel_size: int = 7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'Kernel size must be 3 or 7.'
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 沿通道维做均值/最大聚合：(B, C, H, W) -> 两个 (B, 1, H, W)
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        # 拼接为 (B, 2, H, W) 后卷积压到单通道空间权重
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)

        return self.sigmoid(x)


class CBAM(nn.Module):
    """卷积块注意力模块（CBAM）：先通道注意力、后空间注意力串联调制。

    在 MLMNet 解码器的调制-滤波瓶颈（MFB）中用作默认调制器，
    抑制背景杂波、突出小目标响应。

    Args:
        in_channels: 输入通道数。

    forward 输入输出均为 (B, C, H, W)。
    """

    def __init__(self, in_channels: int):
        super(CBAM, self).__init__()
        self.ca = ChannelAttention(in_channels)
        self.sa = SpatialAttention()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 注意力权重以逐元素乘法施加（先通道后空间，顺序不可交换）
        x = self.ca(x) * x
        x = self.sa(x) * x

        return x


class ResBlock(nn.Module):
    """基础残差块：conv-bn-relu-conv-bn + 捷径相加后再 ReLU。

    Args:
        in_channels: 输入通道数。
        out_channels: 输出通道数。
        stride: 首个卷积的步幅（>1 时空间下采样）。

    forward 输入 (B, C_in, H, W)，输出 (B, C_out, H/stride, W/stride)。
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super(ResBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        # 通道数或空间尺寸变化时，捷径需 1x1 卷积投影对齐，否则恒等捷径
        if stride != 1 or out_channels != in_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride),
                nn.BatchNorm2d(out_channels))
        else:
            self.shortcut = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        if self.shortcut is not None:
            residual = self.shortcut(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += residual
        out = self.relu(out)

        return out


class ResNet(nn.Module):
    """4 级编码器：每级由若干基础块组成，级间 2x2 最大池化下采样。

    Args:
        in_channels: 输入图像通道数（本项目为 3）。
        block: 基础块类（如 ResBlock）。
        num_blocks: 第 2~4 级各自的块数（第 1 级固定 1 个块）。
        nb_filter: 4 级的输出通道数列表。

    forward 输入 (B, C_in, H, W)，返回 4 级特征元组，
    分辨率依次为 H、H/2、H/4、H/8。
    """

    def __init__(self, in_channels: int, block, num_blocks: list, nb_filter: list):
        super(ResNet, self).__init__()
        self.pool = nn.MaxPool2d(2, 2)
        self.encoder_1 = make_layer(block, in_channels, nb_filter[0])
        self.encoder_2 = make_layer(block, nb_filter[0], nb_filter[1], num_blocks=num_blocks[0])
        self.encoder_3 = make_layer(block, nb_filter[1], nb_filter[2], num_blocks=num_blocks[1])
        self.encoder_4 = make_layer(block, nb_filter[2], nb_filter[3], num_blocks=num_blocks[2])

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # 以 384x384 输入、nb_filter=[8,16,32,64] 为例：
        feat_1 = self.encoder_1(x)  # (B, 3, 384, 384) -> (B, 8, 384, 384)
        feat_2 = self.encoder_2(self.pool(feat_1))  # -> (B, 16, 192, 192)
        feat_3 = self.encoder_3(self.pool(feat_2))  # -> (B, 32, 96, 96)
        feat_4 = self.encoder_4(self.pool(feat_3))  # -> (B, 64, 48, 48)

        return feat_1, feat_2, feat_3, feat_4
