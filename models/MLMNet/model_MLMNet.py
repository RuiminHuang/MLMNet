"""MLMNet 主网络：多帧红外小目标检测。

处理流程（见 MLMNet.forward）：
    共享编码器逐帧提特征（base.ResNet）
    → 可选读取长时序记忆上下文（memory_bank）
    → 短时分支 STB：隐式运动补偿（本文件 ShiftAugmentedNeighborhoodAttention 等）
    → 短时分支聚合 STBA：多帧聚合
    → 可选门控融合记忆上下文
    → 渐进解码器出预测

依赖 NATTEN 提供的邻域注意力 CUDA/CPU kernel 做局部相关匹配。
由 models.build_model 按配置实例化。
"""
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import trunc_normal_
from natten.functional import NATTEN2DQKRPBFunction, NATTEN2DAVFunction

from models.MLMNet.base import CBAM, ResBlock, ResNet, make_layer
from models.MLMNet.memory_bank import LongTermTemporalMotionMemoryBank, GatedTemporalMemoryFusion


class ShiftAugmentedNeighborhoodAttention(nn.Module):
    """移位增强邻域注意力（SANA，Shift-Augmented Neighborhood Attention）：把历史帧特征向当前帧对齐。

    先对历史帧特征做分组空间移位（扩大等效感受野），再以当前帧为 Q、
    历史帧为 K/V 做多尺度邻域注意力（NATTEN），得到运动补偿后的特征。

    Args:
        block: 基础卷积块类（如 base.ResBlock），用于融合卷积。
        in_channels: 特征通道数 C。
        shift_size: 分组移位的像素步长；> 0 时通道分 8 组分别向 8 个
            方向平移 shift_size 像素（0 关闭移位分支，此时不创建
            conv_smooth/conv_reduce 子模块）。
        neighborhood_sizes: 各尺度邻域边长列表；须为大于 1 的奇数，
            且受 NATTEN CUDA kernel 限制只支持 3/5/7/9/11/13。
        dilation_rates: 各尺度空洞率（>= 1），None 时全为 1；
            长度须与 neighborhood_sizes 一致。

    Raises:
        AssertionError: 邻域尺寸/空洞率不满足上述约束。
    """

    def __init__(self, block, in_channels: int, shift_size: int, neighborhood_sizes: list,
                 dilation_rates: Optional[list] = None):
        super(ShiftAugmentedNeighborhoodAttention, self).__init__()
        if shift_size > 0:
            self.shifts = [(delta_h, delta_w) for delta_h in [-shift_size, 0, shift_size]
                           for delta_w in [-shift_size, 0, shift_size] if (delta_h, delta_w) != (0, 0)]
            self.num_groups = len(self.shifts)
            self.conv_smooth = nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=self.num_groups)
            self.conv_reduce = nn.Conv2d(in_channels * 2, in_channels, 1)
        self.shift_size = shift_size

        for neighborhood_size in neighborhood_sizes:
            assert neighborhood_size > 1 and neighborhood_size % 2 == 1, \
                f'Neighborhood size must be an odd number greater than 1, got {neighborhood_size}.'
            assert neighborhood_size in [3, 5, 7, 9, 11, 13], \
                f'CUDA kernel only supports neighborhood sizes 3, 5, 7, 9, 11, and 13, got {neighborhood_size}.'
        self.neighborhood_sizes = neighborhood_sizes
        self.num_scales = len(neighborhood_sizes)
        if dilation_rates is None:
            dilation_rates = [1] * self.num_scales
        else:
            assert len(dilation_rates) == self.num_scales, \
                f'Number of dilation rates must be equal to number of neighborhood sizes.'
            for dilation_rate in dilation_rates:
                assert dilation_rate >= 1, f'Dilation rate must be greater than or equal to 1, got {dilation_rate}.'
        self.dilation_rates = dilation_rates

        self.conv_v_list = nn.ModuleList()
        for i, neighborhood_size in enumerate(neighborhood_sizes):
            self.conv_v_list.append(nn.Conv2d(in_channels, in_channels, 1))
            # rpb（相对位置偏置）：每个尺度一个 (1, 2k-1, 2k-1) 参数表，
            # 为邻域内每个相对偏移位置学习一个注意力偏置
            rpb = nn.Parameter(torch.zeros(1, 2 * neighborhood_size - 1, 2 * neighborhood_size - 1))
            trunc_normal_(rpb, mean=0., std=.02, a=-2., b=2.)
            # 注意：参数名 'rpb<i>' 被 forward 中 getattr 反射引用，
            # 且已写入 checkpoint 的 state_dict 键，不得改名
            self.register_parameter(f'rpb{i}', rpb)
        self.conv_fusion = make_layer(block, in_channels * (self.num_scales + 1), in_channels)

    def forward(self, past_frame_feat: torch.Tensor, curr_frame_feat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            past_frame_feat: 历史帧特征，[B*T, C, H, W]。
            curr_frame_feat: 当前帧特征（已沿 T 扩展），[B*T, C, H, W]。

        Returns:
            补偿后的特征，[B*T, C, H, W]。
        """
        _, c, h, w = curr_frame_feat.shape
        compensated_feats = [past_frame_feat]

        # 分组移位：通道分 8 组分别向 8 个方向平移 shift_size 像素，
        # 为快速移动目标提供超出邻域注意力范围的位移候选
        if self.shift_size > 0:
            p = self.shift_size
            # 先四边补零 p 像素，roll 后再裁回，避免循环平移把边缘像素卷到对侧
            padded_past_frame_feat = F.pad(past_frame_feat, [p] * 4)
            groups = torch.chunk(padded_past_frame_feat, self.num_groups, dim=1)
            shifted_groups = [torch.roll(groups[i], shifts=self.shifts[i], dims=(2, 3)) for i in range(self.num_groups)]
            shifted_past_frame_feat = torch.cat(shifted_groups, dim=1)[..., p:-p, p:-p]
            # 分组卷积平滑移位造成的组间错位
            shifted_past_frame_feat = self.conv_smooth(shifted_past_frame_feat)
            # 原始特征与移位特征拼接后 1x1 融合降回 C 通道
            past_frame_feat = torch.cat([past_frame_feat, shifted_past_frame_feat], dim=1)
            past_frame_feat = self.conv_reduce(past_frame_feat)

        # 多尺度邻域匹配：当前帧为 Q、历史帧为 K/V 的邻域注意力，
        # 每个尺度对应一个邻域大小（NATTEN 要求布局 (B, heads, H, W, C)，
        # unsqueeze(1) 即单注意力头）
        Q = curr_frame_feat.unsqueeze(1).permute(0, 1, 3, 4, 2)  # (B*T, C, H, W) -> (B*T, 1, H, W, C)
        K = past_frame_feat.unsqueeze(1).permute(0, 1, 3, 4, 2)  # (B*T, C, H, W) -> (B*T, 1, H, W, C)
        for i in range(self.num_scales):
            V = self.conv_v_list[i](past_frame_feat).unsqueeze(1).permute(0, 1, 3, 4, 2)  # -> (B*T, 1, H, W, C)
            # QK 相关体：每个位置与其 k x k 邻域的相似度（含相对位置偏置 rpb）
            corr_volume = NATTEN2DQKRPBFunction.apply(Q, K, getattr(self, f'rpb{i}'),
                                                      self.neighborhood_sizes[i], self.dilation_rates[i])  # -> (B*T, 1, H, W, k*k)
            normalized_corr_volume = corr_volume.softmax(dim=-1)
            # 按相关权重聚合邻域 V，得到向当前帧对齐的历史特征
            compensated_feat = NATTEN2DAVFunction.apply(normalized_corr_volume, V, self.neighborhood_sizes[i],
                                                        self.dilation_rates[i])  # -> (B*T, 1, H, W, C)
            # (B*T, 1, H, W, C) -> (B*T, 1, C, H, W) -> (B*T, C, H, W)；
            # permute 后内存非连续，view 前必须 contiguous
            compensated_feat = compensated_feat.permute(0, 1, 4, 2, 3).contiguous().view(-1, c, h, w)
            compensated_feats.append(compensated_feat)
        # 原始特征 + num_scales 个尺度的补偿特征沿通道拼接
        compensated_feats = torch.cat(compensated_feats, dim=1)  # (B*T, C*(num_scales+1), H, W)

        return self.conv_fusion(compensated_feats)  # -> (B*T, C, H, W)


class ShortTermBranch(nn.Module):
    """短时分支（STB）：以隐式运动补偿逐特征层级把所有帧向当前帧（最后一帧）对齐。

    输入 all_frame_feats[j] 为 [B, T, C_j, H_j, W_j]；
    输出 all_compensated_feats[j] 为 [B, T*C_j, H_j, W_j]（各帧补偿结果
    沿通道拼接，供后续 STBA 聚合）。

    Args:
        block: 基础卷积块类，透传给各层级 SANA。
        nb_filter: 各层级通道数列表。
        num_levels: 参与补偿的层级数。
        shift_sizes: 各层级 SANA 的分组移位步长列表。
        neighborhood_sizes: 各尺度邻域边长列表（全部层级共用）。
    """

    def __init__(self, block, nb_filter: list, num_levels: int, shift_sizes: list, neighborhood_sizes: list):
        super(ShortTermBranch, self).__init__()
        self.num_levels = num_levels
        self.SANAs = nn.ModuleList([
            ShiftAugmentedNeighborhoodAttention(block, nb_filter[j], shift_sizes[j], neighborhood_sizes)
            for j in range(num_levels)
        ])

    def forward(self, all_frame_feats: List[torch.Tensor]) -> List[torch.Tensor]:
        """逐层级执行运动补偿，输入/输出 shape 见类 docstring。"""
        b, t = all_frame_feats[0].shape[:2]
        curr_frame_feats = [feat[:, -1, :, :, :] for feat in all_frame_feats]
        all_compensated_feats = []
        for j in range(self.num_levels):
            # (B, T, C, H, W) -> (B*T, C, H, W)：全部帧展平进 batch 维
            past_frame_feats = all_frame_feats[j]
            past_frame_feats = past_frame_feats.view(-1, *past_frame_feats.shape[2:])
            # 当前帧复制 T 份，与各历史帧一一配对：
            # (B, C, H, W) -> (B, 1, C, H, W) -> (B, T, C, H, W)
            curr_frame_feat = curr_frame_feats[j]
            expanded_curr_feat = curr_frame_feat.unsqueeze(1).expand(-1, t, -1, -1, -1)
            # expand 产生非连续视图，view 前必须 contiguous 实体化
            # (B, T, C, H, W) -> (B*T, C, H, W)
            expanded_curr_feat = expanded_curr_feat.contiguous().view(-1, *curr_frame_feat.shape[1:])
            compensated_feats = self.SANAs[j](past_frame_feats, expanded_curr_feat)
            # (B*T, C, H, W) -> (B, T, C, H, W)
            compensated_feats = compensated_feats.view(b, t, *compensated_feats.shape[1:])
            # T 帧补偿结果沿通道拼接：(B, T, C, H, W) -> (B, T*C, H, W)
            per_frame_feats = [compensated_feats[:, i, :, :, :] for i in range(t)]
            compensated_feats = torch.cat(per_frame_feats, dim=1)
            all_compensated_feats.append(compensated_feats)

        return all_compensated_feats


class ShortTermBranchAggregation(nn.Module):
    """短时分支聚合（STBA）：多帧聚合，把 T 帧补偿特征沿通道压缩为单帧的短时序上下文。

    每层级 [B, T*C_j, H_j, W_j] -> [B, C_j, H_j, W_j]。

    Args:
        block: 基础卷积块类，用于通道压缩。
        nb_filter: 各层级通道数列表。
        num_frames: 输入帧数 T。
        num_levels: 参与聚合的层级数。
    """

    def __init__(self, block, nb_filter: list, num_frames: int, num_levels: int):
        super(ShortTermBranchAggregation, self).__init__()
        self.num_levels = num_levels
        self.aggregators = nn.ModuleList([
            make_layer(block, nb_filter[j] * num_frames, nb_filter[j])
            for j in range(num_levels)
        ])

    def forward(self, compensated_feats: List[torch.Tensor]) -> List[torch.Tensor]:
        """逐层级压缩帧维，shape 变换见类 docstring。"""
        return [self.aggregators[j](compensated_feats[j]) for j in range(self.num_levels)]


class ModulationFilteringBottleneck(nn.Module):
    """调制-滤波瓶颈（MFB）：先经注意力调制（默认 CBAM）再卷积滤波。

    Args:
        block: 卷积滤波使用的基础块类。
        in_channels: 输入通道数。
        out_channels: 滤波后的输出通道数。
        modulator: 调制器类（构造签名为 modulator(in_channels)）。
    """

    def __init__(self, block, in_channels: int, out_channels: int, modulator):
        super(ModulationFilteringBottleneck, self).__init__()
        self.modulator = modulator(in_channels)
        self.filter = make_layer(block, in_channels, out_channels)

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        """先调制后滤波：(B, C_in, H, W) -> (B, C_out, H, W)。"""
        return self.filter(self.modulator(v))


class DecoderStage(nn.Module):
    """解码单元：输入特征 v 经 MFB 调制滤波得到特征 z，再由预测头出该级预测。

    Args:
        block: MFB 内卷积滤波的基础块类。
        in_channels: 输入特征 v 的通道数。
        out_channels: 滤波特征 z 的通道数。
        num_classes: 预测头输出通道数（本项目为 1）。
        modulator: MFB 的调制器类。
    """

    def __init__(self, block, in_channels: int, out_channels: int, num_classes: int, modulator):
        super(DecoderStage, self).__init__()
        self.MFB = ModulationFilteringBottleneck(block, in_channels, out_channels, modulator)
        self.head_z = nn.Conv2d(out_channels, num_classes, 1)

    def forward(self, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """返回 (z, pred_z)：滤波特征与该级预测。"""
        z = self.MFB(v)
        pred_z = self.head_z(z)  # 该级预测 p(y|z)：来自调制滤波后的特征

        return z, pred_z


class ProgressiveDecoder(nn.Module):
    """渐进解码器：自深到浅逐级上采样融合，每级带一个预测头。

    返回 (最终预测 pred_z_1, 各级 pred_z 列表)，
    深层预测经 4 倍/2 倍上采样对齐到最浅层分辨率。

    Args:
        num_classes: 预测头输出通道数。
        block: 各级 MFB 的基础卷积块类。
        nb_filter: 编码器各层级通道数列表。
        modulator: 各级 MFB 的调制器类。
    """

    def __init__(self, num_classes: int, block, nb_filter: list, modulator):
        super(ProgressiveDecoder, self).__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.up_4 = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True)
        self.decoder_3 = DecoderStage(block, nb_filter[2] + nb_filter[3], nb_filter[2], num_classes, modulator)
        self.decoder_2 = DecoderStage(block, nb_filter[1] + nb_filter[2], nb_filter[1], num_classes, modulator)
        self.decoder_1 = DecoderStage(block, nb_filter[0] + nb_filter[1], nb_filter[0], num_classes, modulator)

    def forward(self, short_temporal_contexts: List[torch.Tensor]) -> tuple:
        """输入 4 级短时序上下文列表（浅->深），返回值结构见类 docstring。"""
        # 自深到浅逐级解码：跳连当前层短时序上下文 + 上采样的深层滤波特征 z
        z_3, pred_z_3 = self.decoder_3(torch.cat([short_temporal_contexts[2], self.up(short_temporal_contexts[3])], 1))
        # 深层预测上采样到最浅层（全）分辨率，供损失与 mask 对齐
        pred_z_3 = self.up_4(pred_z_3)
        z_2, pred_z_2 = self.decoder_2(torch.cat([short_temporal_contexts[1], self.up(z_3)], 1))
        pred_z_2 = self.up(pred_z_2)
        z_1, pred_z_1 = self.decoder_1(torch.cat([short_temporal_contexts[0], self.up(z_2)], 1))

        # 最浅级预测 pred_z_1 即最终输出；列表按 浅->深 排列
        return pred_z_1, [pred_z_1, pred_z_2, pred_z_3]


class MLMNet(nn.Module):
    """多帧红外小目标检测网络。

    流程：共享编码器逐帧提特征 → （可选）读取长时序记忆上下文 →
    短时分支（STB，隐式运动补偿）→ 短时分支聚合（STBA，多帧聚合）→
    （可选）门控融合记忆上下文 → 渐进解码器出预测。

    Args:
        num_frames: 单次输入帧数 T。
        num_classes: 输出预测通道数（本项目为 1）。
        in_channels: 输入图像通道数（灰度复制为 3 通道）。
        block: 基础卷积块类（默认 ResBlock）。
        num_blocks: 编码器第 2~4 级的块数。
        nb_filter: 各层级通道数（默认 4 级 [8, 16, 32, 64]）。
        shift_sizes: 各层级 SANA 的分组移位步长。
        neighborhood_sizes: SANA 各尺度邻域边长。
        modulator: 解码器 MFB 的调制器类（默认 CBAM）。
        deep_supervision: 是否返回各级预测列表（多尺度深监督）。
        use_long_temporal_memory: 是否启用跨帧窗口的长时序记忆库。
        long_temporal_memory_cfg: 记忆库配置（levels/memory_size/
            write_stride/min_temporal_gap/key_reduction/topk/
            use_motion_score/detach_update/gate_init_bias/
            context_dropout）。

    Raises:
        ValueError: long_temporal_memory_cfg 含未知配置键。
    """

    def __init__(self, num_frames: int = 5, num_classes: int = 1, in_channels: int = 3,
                 block=ResBlock, num_blocks: list = [2, 2, 2],
                 nb_filter: list = [8, 16, 32, 64], shift_sizes: list = [3, 3, 3, 3],
                 neighborhood_sizes: list = [3, 5, 7],
                 modulator=CBAM, deep_supervision: bool = False,
                 use_long_temporal_memory: bool = False, long_temporal_memory_cfg: Optional[dict] = None):
        super(MLMNet, self).__init__()
        num_levels = len(nb_filter)
        self.deep_supervision = deep_supervision
        self.use_long_temporal_memory = use_long_temporal_memory

        self.encoder = ResNet(in_channels, block, num_blocks, nb_filter)
        self.STB = ShortTermBranch(block, nb_filter, num_levels, shift_sizes, neighborhood_sizes)
        self.STBA = ShortTermBranchAggregation(block, nb_filter, num_frames, num_levels)
        self.decoder = ProgressiveDecoder(num_classes, block, nb_filter, modulator)

        memory_cfg = {} if long_temporal_memory_cfg is None else dict(long_temporal_memory_cfg)
        long_memory_levels = memory_cfg.pop('levels', [2, 3])
        long_memory_size = memory_cfg.pop('memory_size', 32)
        long_memory_write_stride = memory_cfg.pop('write_stride', 4)
        long_memory_min_gap = memory_cfg.pop('min_temporal_gap', num_frames)
        long_memory_key_reduction = memory_cfg.pop('key_reduction', 2)
        long_memory_topk = memory_cfg.pop('topk', 4)
        long_memory_use_motion_score = memory_cfg.pop('use_motion_score', True)
        long_memory_detach_update = memory_cfg.pop('detach_update', True)
        long_memory_gate_init_bias = memory_cfg.pop('gate_init_bias', None)
        long_memory_context_dropout = memory_cfg.pop('context_dropout', 0.0)
        if memory_cfg:
            raise ValueError(f'Unknown long_temporal_memory_cfg keys: {list(memory_cfg.keys())}')

        self.long_temporal_memory = LongTermTemporalMotionMemoryBank(
            nb_filter,
            levels=long_memory_levels,
            memory_size=long_memory_size,
            write_stride=long_memory_write_stride,
            min_temporal_gap=long_memory_min_gap,
            key_reduction=long_memory_key_reduction,
            topk=long_memory_topk,
            use_motion_score=long_memory_use_motion_score,
            detach_update=long_memory_detach_update
        )
        self.long_temporal_fusion = GatedTemporalMemoryFusion(
            nb_filter,
            levels=long_memory_levels,
            gate_init_bias=long_memory_gate_init_bias,
            context_dropout=long_memory_context_dropout
        )

    def reset_memory(self, seq_ids=None) -> None:
        """清空长时序记忆缓存（seq_ids 为 None 时清空全部序列）。"""
        self.long_temporal_memory.reset_memory(seq_ids=seq_ids)

    def forward(self, x: torch.Tensor, seq_ids=None, frame_ids=None,
                update_memory: Optional[bool] = None, force_memory_update: bool = False):
        """
        Args:
            x: 多帧输入，[B, C, T, H, W]（最后一帧为当前帧）。
            seq_ids/frame_ids: 各样本的序列号/帧号，供记忆库按序列隔离缓存。
            update_memory: 是否把当前帧特征写入记忆库；None 时默认
                "仅在 eval 模式写入"（训练中由调用方显式传 True）。

        Returns:
            交给主损失的"主预测"main_pred = deep_supervision 时为各级预测列表
            pred_z_list（多尺度深监督），否则为单个全分辨率 pred（= pred_z_list[0]，
            形状 [B, num_classes, H, W]）。
        """
        b, c, t, h, w = x.shape
        # (B, C, T, H, W) -> (B, T, C, H, W)：帧维提前以便展平进 batch；
        # permute 后非连续，view 前必须 contiguous
        x = x.permute(0, 2, 1, 3, 4).contiguous()

        # 帧特征提取：全部帧展平后共享编码器，(B*T, C, H, W) 输入
        all_frame_feats = self.encoder(x.view(-1, c, h, w))
        # 每级特征还原帧维：num_levels(4) 个 (B, T, C_j, H_j, W_j)，
        # 输入 384x384 时各级为 (8,384,384)/(16,192,192)/(32,96,96)/(64,48,48)
        all_frame_feats = [feat.view(b, t, *feat.shape[1:]) for feat in all_frame_feats]

        # 记忆库读取用 STB 之前的原始特征：保留未被补偿抹平的位移线索
        if self.use_long_temporal_memory:
            long_temporal_contexts = self.long_temporal_memory.read(
                all_frame_feats,
                seq_ids=seq_ids,
                frame_ids=frame_ids
            )

        # 短时分支（隐式运动补偿）：各历史帧向当前帧对齐
        all_compensated_feats = self.STB(all_frame_feats)

        # 短时分支聚合（多帧聚合）：T 帧压缩为单帧的短时序上下文
        short_temporal_contexts = self.STBA(all_compensated_feats)

        # 门控融合长时序上下文（仅记忆库启用的层级）
        if self.use_long_temporal_memory:
            short_temporal_contexts = self.long_temporal_fusion(short_temporal_contexts, long_temporal_contexts)

        # 渐进解码器：输出最终预测与各级预测
        pred, pred_z_list = self.decoder(short_temporal_contexts)

        # 写记忆的默认策略：eval（逐帧顺序推理）自动写入；
        # 训练时由调用方显式传 update_memory=True（见 train.py sequence batching）
        if update_memory is None:
            update_memory = not self.training

        # 读在前、写在后：当前帧特征本轮不会读到自己
        if self.use_long_temporal_memory and update_memory:
            self.long_temporal_memory.update(
                all_frame_feats,
                seq_ids=seq_ids,
                frame_ids=frame_ids,
                force=force_memory_update
            )

        # deep_supervision 时把各级预测都交给主损失（多尺度深监督），否则仅用
        # 最终全分辨率预测 pred（= pred_z_list[0]）；deep_supervision=False 时返回值
        # 与原实现逐 bit 一致，不影响 baseline/记忆实验/冒烟基线
        return pred_z_list if self.deep_supervision else pred
