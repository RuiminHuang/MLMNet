"""长时序运动记忆库：跨帧窗口缓存历史特征并按运动线索检索。

MLMNet 单次前向只看 T（默认 5）帧，快速小目标的长程运动信息会丢失。
本模块在 STB（短时分支的运动补偿）之前缓存各帧的原始编码器特征——补偿会把
历史帧对齐到当前帧、抹平位移线索，因此记忆必须取自补偿前。

主要成员：
- LongTermTemporalMemoryLevel: 单个特征层级的记忆读取头（注意力检索）；
- LongTermTemporalMotionMemoryBank: 按序列 id 隔离的多层级 FIFO 缓存，
  提供 read/update/reset_memory 接口，被 MLMNet.forward 调用；
- GatedTemporalMemoryFusion: 把检索到的记忆上下文门控融合回当前的短时序上下文。

配置入口为 model.network.long_temporal_memory_cfg（configs/*.yaml）。
"""
import math
from typing import List, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class LongTermTemporalMemoryLevel(nn.Module):
    """单个特征层级的长时序记忆读取头。

    以当前帧特征为 query、与各条历史记忆的运动差分为 key 做逐像素
    注意力，聚合历史特征生成长时序上下文。

    Args:
        in_channels: 该层级特征通道数 C。
        key_reduction: Q/K 投影的通道压缩比（key_channels = C // 该值）。
        topk: 每个像素位置仅保留注意力最高的 k 条记忆（None 关闭稀疏化）。
        use_motion_score: 是否附加基于运动差分的显著性打分分支。

    Raises:
        ValueError: key_reduction < 1，或 topk 非 None 且 < 1。
    """

    def __init__(self, in_channels: int, key_reduction: int = 2, topk: Optional[int] = 4,
                 use_motion_score: bool = True):
        super(LongTermTemporalMemoryLevel, self).__init__()
        if key_reduction < 1:
            raise ValueError(f'key_reduction must be >= 1, got {key_reduction}.')
        if topk is not None and topk < 1:
            raise ValueError(f'topk must be None or >= 1, got {topk}.')

        key_channels = max(in_channels // key_reduction, 1)
        self.topk = topk
        self.scale = 1.0 / math.sqrt(key_channels)

        self.query_proj = nn.Conv2d(in_channels, key_channels, 1)
        self.key_proj = nn.Conv2d(in_channels, key_channels, 1)
        self.value_proj = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, 3, padding=1)
        )

        if use_motion_score:
            hidden_channels = max(in_channels // 4, 1)
            self.motion_score = nn.Sequential(
                nn.Conv2d(in_channels, hidden_channels, 1),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden_channels, 1, 1)
            )
        else:
            self.motion_score = None

        self.out_proj = nn.Conv2d(in_channels, in_channels, 1)

    def forward(self, current_feat: torch.Tensor, memory_feats: torch.Tensor) -> torch.Tensor:
        """从缓存的历史特征中读取长时序上下文。

        Args:
            current_feat: 当前帧特征，(B, C, H, W)。
            memory_feats: 缓存的历史特征，(B, M, C, H, W)，M 为记忆条数。

        Returns:
            长时序上下文，(B, C, H, W)；M == 0 时返回全零。

        Raises:
            ValueError: 输入维度或两者 shape 不兼容。
        """
        if current_feat.dim() != 4:
            raise ValueError(f'current_feat must be [B, C, H, W], got {tuple(current_feat.shape)}.')
        if memory_feats.dim() != 5:
            raise ValueError(f'memory_feats must be [B, M, C, H, W], got {tuple(memory_feats.shape)}.')

        b, c, h, w = current_feat.shape
        mem_b, num_memory, mem_c, mem_h, mem_w = memory_feats.shape
        if (mem_b, mem_c, mem_h, mem_w) != (b, c, h, w):
            raise ValueError(
                'current_feat and memory_feats shapes are incompatible: '
                f'{tuple(current_feat.shape)} vs {tuple(memory_feats.shape)}.'
            )
        if num_memory == 0:
            return torch.zeros_like(current_feat)

        # 运动差分：以 |当前帧 - 历史帧| 编码目标位移线索，作为记忆检索的键
        current_expand = current_feat.unsqueeze(1).expand(-1, num_memory, -1, -1, -1)
        motion_feats = torch.abs(current_expand - memory_feats)

        motion_flat = motion_feats.contiguous().view(b * num_memory, c, h, w)
        memory_flat = memory_feats.contiguous().view(b * num_memory, c, h, w)

        # 逐像素点积注意力：query 来自当前帧，key 来自运动差分，[B, M, H, W]
        query = self.query_proj(current_feat).unsqueeze(1)
        key = self.key_proj(motion_flat).view(b, num_memory, -1, h, w)
        logits = (query * key).sum(dim=2) * self.scale

        if self.motion_score is not None:
            logits = logits + self.motion_score(motion_flat).view(b, num_memory, h, w)

        # top-k 稀疏化：仅保留响应最高的 k 条记忆参与聚合，其余置 -inf 抑制无关历史帧
        if self.topk is not None and self.topk < num_memory:
            topk_values, topk_indices = torch.topk(logits, k=self.topk, dim=1)
            sparse_logits = torch.full_like(logits, float('-inf'))
            logits = sparse_logits.scatter(1, topk_indices, topk_values)

        # 沿记忆维 softmax：每个像素位置在 M 条记忆间分配注意力
        weights = torch.softmax(logits, dim=1)

        # value 同时编码历史外观（memory）与位移线索（motion），
        # 拼接后投影：(B*M, 2C, H, W) -> (B*M, C, H, W)
        value_input = torch.cat([memory_flat, motion_flat], dim=1)
        values = self.value_proj(value_input).view(b, num_memory, c, h, w)
        # (B, M, 1, H, W) * (B, M, C, H, W) 沿 M 加权求和 -> (B, C, H, W)
        context = (weights.unsqueeze(2) * values).sum(dim=1)

        return self.out_proj(context)


class LongTermTemporalMotionMemoryBank(nn.Module):
    """按序列隔离的多层级 FIFO 长时序记忆库（取 STB 之前的特征）。

    缓存以序列 id 为键（cache_dict），同一 batch 内的多条视频流互不
    共享历史；未提供 seq_ids 时全部写入 GLOBAL_SEQ_ID 单一缓存。

    单条序列的缓存结构::

        cache_dict[seq_id] = {
            'features': [各层级的特征列表, 每项 (1, C_j, H_j, W_j)],
            'frame_ids': [已写入帧的帧号，与 features 各列表一一对应],
            'frame_counter': 该序列已处理的帧计数（决定 write_stride 采样）,
        }

    用法示例（逐帧顺序推理）::

        bank.reset_memory()                     # 序列开始前清空
        for frame_id, frames in enumerate(video):
            ctx = bank.read(feats, seq_ids=['seqA'], frame_ids=[frame_id])
            ...
            bank.update(feats, seq_ids=['seqA'], frame_ids=[frame_id])

    Args:
        nb_filter: 各层级通道数列表（长度即 num_levels）。
        levels: 启用记忆的层级下标集合；None 表示全部层级。
        memory_size: 每条序列的最大记忆条数（FIFO，满则淘汰最旧）。
        write_stride: 写入步长——每处理 write_stride 帧写入一次。
        min_temporal_gap: 读取时的最小时间间隔——只有帧号早于当前帧
            至少该间隔的记忆才可见，保证读到的是"长时"信息。
        key_reduction / topk / use_motion_score: 透传给各层级读取头。
        detach_update: 写入时是否 detach（True 避免梯度穿越历史帧、
            也防止缓存持有旧计算图导致显存膨胀）。

    Raises:
        ValueError: memory_size/write_stride/min_temporal_gap/levels 非法。
    """

    GLOBAL_SEQ_ID = '__global__'

    def __init__(self, nb_filter: list, levels: Optional[list] = None, memory_size: int = 32,
                 write_stride: int = 4, min_temporal_gap: int = 5, key_reduction: int = 2,
                 topk: Optional[int] = 4, use_motion_score: bool = True, detach_update: bool = True):
        super(LongTermTemporalMotionMemoryBank, self).__init__()
        if memory_size < 1:
            raise ValueError(f'memory_size must be >= 1, got {memory_size}.')
        if write_stride < 1:
            raise ValueError(f'write_stride must be >= 1, got {write_stride}.')
        if min_temporal_gap < 0:
            raise ValueError(f'min_temporal_gap must be >= 0, got {min_temporal_gap}.')

        self.num_levels = len(nb_filter)
        if levels is None:
            levels = list(range(self.num_levels))
        self.levels = set(levels)

        invalid_levels = [level for level in self.levels if level < 0 or level >= self.num_levels]
        if invalid_levels:
            raise ValueError(f'Invalid memory levels {invalid_levels}; expected values in [0, {self.num_levels - 1}].')

        self.memory_size = memory_size
        self.write_stride = write_stride
        self.min_temporal_gap = min_temporal_gap
        self.detach_update = detach_update

        self.memory_levels = nn.ModuleList([
            LongTermTemporalMemoryLevel(channels, key_reduction=key_reduction, topk=topk,
                                        use_motion_score=use_motion_score)
            for channels in nb_filter
        ])
        self.reset_memory()

    @staticmethod
    def _to_python_scalar(value):
        """单元素张量转 Python 标量（多元素转 list，非张量原样返回）。"""
        if torch.is_tensor(value):
            if value.numel() != 1:
                return value.detach().cpu().view(-1).tolist()
            return value.detach().cpu().view(-1)[0].item()
        return value

    @staticmethod
    def _to_list(value) -> list:
        """把 str/Tensor/标量/序列 统一转换为 Python list（不做元素级转换）。

        此前 seq_ids/frame_ids/flags 三处归一化各自重复这段分支逻辑。
        """
        if isinstance(value, str):
            return [value]
        if torch.is_tensor(value):
            return value.detach().cpu().view(-1).tolist()
        if not isinstance(value, (list, tuple)):
            return [value]
        return list(value)

    @staticmethod
    def _broadcast_to_batch(values: list, batch_size: int, label: str) -> list:
        """长度为 1 时广播到 batch_size，长度不匹配时报错。"""
        if len(values) == 1 and batch_size > 1:
            values = values * batch_size
        if len(values) != batch_size:
            raise ValueError(f'Expected {batch_size} {label}, got {len(values)}.')
        return values

    @classmethod
    def _normalize_seq_ids(cls, seq_ids, batch_size: int) -> list:
        """把任意形式的 seq_ids 归一化为长度 batch_size 的字符串列表。"""
        if seq_ids is None:
            return [cls.GLOBAL_SEQ_ID for _ in range(batch_size)]
        seq_ids = [str(cls._to_python_scalar(seq_id)) for seq_id in cls._to_list(seq_ids)]
        return cls._broadcast_to_batch(seq_ids, batch_size, 'seq_ids')

    @classmethod
    def _normalize_frame_ids(cls, frame_ids, seq_ids: list, cache_dict: dict) -> list:
        """把任意形式的 frame_ids 归一化为与 seq_ids 等长的 int 列表。"""
        if frame_ids is None:
            # 未提供帧号时以各序列缓存的帧计数器代替（新序列从 0 开始）
            frame_ids = []
            for seq_id in seq_ids:
                cache = cache_dict.get(seq_id)
                frame_ids.append(0 if cache is None else cache['frame_counter'])
            return frame_ids

        frame_ids = [int(cls._to_python_scalar(frame_id)) for frame_id in cls._to_list(frame_ids)]
        return cls._broadcast_to_batch(frame_ids, len(seq_ids), 'frame_ids')

    @classmethod
    def _normalize_flags(cls, flags, batch_size: int) -> list:
        """把布尔/序列形式的 force 标志归一化为长度 batch_size 的 bool 列表。"""
        if isinstance(flags, bool):
            return [flags for _ in range(batch_size)]
        flags = [bool(flag) for flag in cls._to_list(flags)]
        return cls._broadcast_to_batch(flags, batch_size, 'flags')

    def _new_cache(self) -> dict:
        """创建一条序列的空缓存（结构见类 docstring）。"""
        return {
            'features': [[] for _ in range(self.num_levels)],
            'frame_ids': [],
            'frame_counter': 0,
        }

    def _get_cache(self, seq_id: str, create: bool = True) -> Optional[dict]:
        """取指定序列的缓存；create=False 且不存在时返回 None（只读场景）。"""
        if seq_id not in self.cache_dict:
            if not create:
                return None
            self.cache_dict[seq_id] = self._new_cache()
        return self.cache_dict[seq_id]

    def reset_memory(self, seq_ids=None) -> None:
        """清空记忆缓存。

        Args:
            seq_ids: None 清空全部序列；否则仅删除指定序列的缓存
                （序列切换/chunk 边界时调用）。
        """
        if seq_ids is None:
            self.cache_dict = {}
            return

        for seq_id in self._to_list(seq_ids):
            self.cache_dict.pop(str(self._to_python_scalar(seq_id)), None)

    def memory_length(self, seq_id=None) -> Union[int, dict]:
        """查询记忆条数（调试/测试用）。

        Args:
            seq_id: 指定序列时返回其条数（int）；None 时若只有全局缓存
                返回其条数，否则返回 {序列 id: 条数} 字典。
        """
        if seq_id is not None:
            cache = self.cache_dict.get(str(self._to_python_scalar(seq_id)))
            return 0 if cache is None else len(cache['frame_ids'])
        if len(self.cache_dict) == 1 and self.GLOBAL_SEQ_ID in self.cache_dict:
            return len(self.cache_dict[self.GLOBAL_SEQ_ID]['frame_ids'])
        return {seq: len(cache['frame_ids']) for seq, cache in self.cache_dict.items()}

    def _valid_memory_indices(self, cache: Optional[dict], frame_id: int) -> list:
        """返回对当前帧可见的记忆下标：仅保留时间上早于当前帧至少
        min_temporal_gap 帧的记忆（保证读到的是长时信息而非邻帧）。"""
        if cache is None or not cache['frame_ids']:
            return []
        return [
            idx for idx, memory_frame_id in enumerate(cache['frame_ids'])
            if frame_id - memory_frame_id >= self.min_temporal_gap
        ]

    def read(self, all_frame_feats: List[torch.Tensor], seq_ids=None,
             frame_ids=None) -> List[torch.Tensor]:
        """从各序列的 FIFO 缓存读取长时序上下文（不修改缓存）。

        Args:
            all_frame_feats: STB 之前的各层级编码器特征列表，
                每项 (B, T, C_j, H_j, W_j)。
            seq_ids: 各样本的序列 id（str/张量/列表，None 用全局缓存）。
            frame_ids: 各样本的帧号（None 时用缓存的帧计数器代替）。

        Returns:
            与层级对齐的上下文列表，每项 (B, C_j, H_j, W_j)；
            未启用记忆的层级、以及无可见记忆的样本为全零。

        Raises:
            ValueError: 特征层级数与构造时不一致。
        """
        if len(all_frame_feats) != self.num_levels:
            raise ValueError(f'Expected {self.num_levels} feature levels, got {len(all_frame_feats)}.')

        batch_size = all_frame_feats[0].shape[0]
        seq_ids = self._normalize_seq_ids(seq_ids, batch_size)
        frame_ids = self._normalize_frame_ids(frame_ids, seq_ids, self.cache_dict)

        contexts = []
        for level, level_feats in enumerate(all_frame_feats):
            # 取窗口内最后一帧（当前帧）作为 query，(B, T, C, H, W) -> (B, C, H, W)
            current_feat = level_feats[:, -1]
            if level not in self.levels:
                # 未启用记忆的层级：占位全零，保持列表与层级对齐
                contexts.append(torch.zeros_like(current_feat))
                continue

            # batch 内各样本可能属于不同序列，须逐样本独立检索
            level_contexts = []
            for sample_idx, (seq_id, frame_id) in enumerate(zip(seq_ids, frame_ids)):
                sample_current_feat = current_feat[sample_idx:sample_idx + 1]
                cache = self._get_cache(seq_id, create=False)
                valid_indices = self._valid_memory_indices(cache, frame_id)
                if not valid_indices:
                    # 序列开头/间隔不足：无可见记忆，返回全零上下文
                    level_contexts.append(torch.zeros_like(sample_current_feat))
                    continue

                level_cache = cache['features'][level]
                # M 条 (1, C, H, W) 记忆沿新维堆叠 -> (1, M, C, H, W)
                memory_feats = torch.stack([level_cache[idx] for idx in valid_indices], dim=1)
                level_contexts.append(self.memory_levels[level](sample_current_feat, memory_feats))

            contexts.append(torch.cat(level_contexts, dim=0))

        return contexts

    def update(self, all_frame_feats: List[torch.Tensor], seq_ids=None,
               frame_ids=None, force=False) -> None:
        """把当前帧（STB 前）特征写入各序列的 FIFO 缓存。

        Args:
            all_frame_feats / seq_ids / frame_ids: 同 read。
            force: 为 True（可逐样本给出）时无视 write_stride 强制写入。

        Raises:
            ValueError: 特征层级数与构造时不一致。
        """
        if len(all_frame_feats) != self.num_levels:
            raise ValueError(f'Expected {self.num_levels} feature levels, got {len(all_frame_feats)}.')

        batch_size = all_frame_feats[0].shape[0]
        seq_ids = self._normalize_seq_ids(seq_ids, batch_size)
        frame_ids = self._normalize_frame_ids(frame_ids, seq_ids, self.cache_dict)
        force_flags = self._normalize_flags(force, batch_size)

        for sample_idx, (seq_id, frame_id, force_flag) in enumerate(zip(seq_ids, frame_ids, force_flags)):
            cache = self._get_cache(seq_id, create=True)
            # 稀疏写入：每 write_stride 帧写一次（force 可跳过该限制）；
            # already_written 防止同一帧因重复前向被写入两次
            should_write = force_flag or (cache['frame_counter'] % self.write_stride == 0)
            already_written = frame_id in cache['frame_ids']

            if should_write and not already_written:
                for level in self.levels:
                    # 取该样本当前帧的特征切片，(1, C, H, W)
                    current_feat = all_frame_feats[level][sample_idx:sample_idx + 1, -1]
                    if self.detach_update:
                        # 断开梯度：既避免梯度穿越历史帧，也防止缓存
                        # 长期持有计算图导致显存膨胀
                        current_feat = current_feat.detach()
                    level_feature_cache = cache['features'][level]
                    level_feature_cache.append(current_feat)

                cache['frame_ids'].append(frame_id)

                # FIFO 淘汰：超出容量时丢弃最旧的记忆
                while len(cache['frame_ids']) > self.memory_size:
                    cache['frame_ids'].pop(0)
                    for level in self.levels:
                        level_feature_cache = cache['features'][level]
                        if level_feature_cache:
                            level_feature_cache.pop(0)

            # 帧计数无论是否写入都递增（write_stride 的相位基准）
            cache['frame_counter'] += 1

    def forward(self, all_frame_feats: List[torch.Tensor], seq_ids=None, frame_ids=None,
                update: bool = False, force_update: bool = False) -> List[torch.Tensor]:
        """先读后（可选）写的便捷入口；MLMNet 实际分开调用 read/update。"""
        contexts = self.read(all_frame_feats, seq_ids=seq_ids, frame_ids=frame_ids)
        if update:
            self.update(all_frame_feats, seq_ids=seq_ids, frame_ids=frame_ids, force=force_update)
        return contexts


class GatedTemporalMemoryFusion(nn.Module):
    """把长时序记忆上下文门控融合进当前帧的短时序上下文。

    每层级：fused = short_temporal_context + gate * refine(context)，其中
    gate = sigmoid(conv1x1([short_temporal_context, context]))——由短时序
    上下文与记忆上下文共同决定注入多少记忆信息（无记忆时 context 为零，
    退化为近似恒等）。

    Args:
        nb_filter: 各层级通道数列表。
        levels: 参与融合的层级集合（须与记忆库的 levels 一致），
            未启用的层级原样透传短时序上下文。
        gate_init_bias: 门控卷积 bias 的初始值；None 保持默认初始化
            （bias≈0，初始 gate≈0.5）。取负值（如 -2 → 初始 gate≈0.12）
            可让记忆通路从"近关"起步，待记忆上下文变得可靠后由训练
            逐步打开，降低训练早期噪声上下文对标定的干扰。
        context_dropout: 训练期对记忆上下文的通道级 dropout 概率
            （0 关闭）；防止解码器过度依赖记忆通路。

    Raises:
        ValueError: levels 下标越界，或 context_dropout 不在 [0, 1)。
    """

    def __init__(self, nb_filter: list, levels: Optional[list] = None,
                 gate_init_bias: Optional[float] = None, context_dropout: float = 0.0):
        super(GatedTemporalMemoryFusion, self).__init__()
        self.num_levels = len(nb_filter)
        if levels is None:
            levels = list(range(self.num_levels))
        self.levels = set(levels)

        invalid_levels = [level for level in self.levels if level < 0 or level >= self.num_levels]
        if invalid_levels:
            raise ValueError(f'Invalid fusion levels {invalid_levels}; expected values in [0, {self.num_levels - 1}].')
        if not 0.0 <= context_dropout < 1.0:
            raise ValueError(f'context_dropout must be in [0, 1), got {context_dropout}.')
        self.context_dropout = context_dropout

        self.gates = nn.ModuleList([
            nn.Conv2d(channels * 2, channels, 1)
            for channels in nb_filter
        ])
        if gate_init_bias is not None:
            for gate in self.gates:
                nn.init.constant_(gate.bias, float(gate_init_bias))
        self.refines = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(channels, channels, 1)
            )
            for channels in nb_filter
        ])

    def forward(self, short_temporal_contexts: List[torch.Tensor],
                temporal_contexts: List[torch.Tensor]) -> List[torch.Tensor]:
        """逐层级融合短时序上下文与记忆上下文。

        Args:
            short_temporal_contexts: 各层级当前短时序上下文列表，每项 (B, C_j, H_j, W_j)。
            temporal_contexts: 记忆库 read 返回的上下文列表，shape 同上。

        Returns:
            融合后的短时序上下文列表（未启用层级原样返回）。

        Raises:
            ValueError: 列表长度或某层级两者 shape 不一致。
        """
        if len(short_temporal_contexts) != self.num_levels:
            raise ValueError(f'Expected {self.num_levels} short temporal contexts, '
                             f'got {len(short_temporal_contexts)}.')
        if len(temporal_contexts) != self.num_levels:
            raise ValueError(f'Expected {self.num_levels} temporal contexts, got {len(temporal_contexts)}.')

        fused_short_temporal_contexts = []
        for level, short_temporal_context in enumerate(short_temporal_contexts):
            context = temporal_contexts[level]
            if level not in self.levels:
                # 未启用融合的层级：短时序上下文原样透传
                fused_short_temporal_contexts.append(short_temporal_context)
                continue
            if short_temporal_context.shape != context.shape:
                raise ValueError(
                    f'Short temporal context and memory context shapes must match at level {level}, '
                    f'got {tuple(short_temporal_context.shape)} and {tuple(context.shape)}.'
                )

            # 训练期通道级 dropout：门控与精炼看到同一份丢弃后的上下文
            if self.context_dropout > 0 and self.training:
                context = F.dropout2d(context, p=self.context_dropout, training=True)

            # gate ∈ (0, 1)：逐像素决定注入多少精炼后的记忆信息（残差式）
            gate = torch.sigmoid(self.gates[level](torch.cat([short_temporal_context, context], dim=1)))
            fused_short_temporal_contexts.append(short_temporal_context + gate * self.refines[level](context))

        return fused_short_temporal_contexts
