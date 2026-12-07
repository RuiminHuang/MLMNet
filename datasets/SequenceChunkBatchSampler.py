"""按序列成块采样的 BatchSampler，为长时序记忆库提供时间连续的训练批。

普通随机打乱会破坏帧间时序，记忆库将无历史可读；本采样器保证同一
"流"（stream）在连续 chunk_length 个 batch 内按帧序推进，训练循环
只需在 chunk 边界清空记忆库（见 train.py training 中的 reset）。
"""
import random
from typing import Optional

from torch.utils.data import Sampler


class SequenceChunkBatchSampler(Sampler):
    """多序列流、按时间推进的 batch 采样器。

    每个 epoch 产出 num_groups_per_epoch 个"组"（group）；每组：
    1. 选 streams_per_batch * world_size 条不同序列作为并行流
       （随机采样，或 coverage_mode 下按 epoch 级轮转保证覆盖）；
    2. 每条流在其序列内随机选一个片段，按 temporal_stride 间隔取
       chunk_length 帧（stride=1 即连续片段）；
    3. 依次产出 chunk_length 个 batch——第 t 个 batch 是所有流各自的
       第 t 帧样本，因此 batch 内是不同序列、batch 间同流按时间推进。

    示例（streams_per_batch=2, chunk_length=3，单卡）：
        组内产出 3 个 batch: [A0, B0] -> [A1, B1] -> [A2, B2]
        （A/B 为两条序列流，数字为片段内帧序）

    DDP 场景：所有 rank 用相同 seed 采样出相同的全局流集合，再按
    rank 切片取本卡的 streams_per_batch 条，保证各卡数据不重叠。

    Args:
        dataset: 须提供 sequence_to_indices（{序列 id: 按帧序排列的
            样本索引列表}）的数据集。
        streams_per_batch: 每个 batch 的序列流数（即单卡 batch_size）。
        chunk_length: 每条流连续推进的帧数（即组内 batch 数）。
        temporal_stride: 流内相邻两步的帧间隔（>= 1）。慢速目标序列中
            相邻样本的输入帧窗口高度重叠，加大间隔可降低组内连续
            迭代的梯度相关性；chunk 的时间跨度为
            (chunk_length - 1) * temporal_stride + 1。
        coverage_mode: True 时序列选取按 epoch 级不放回轮转（随机排列
            逐组消费，耗尽后重新洗牌续上），保证每个 epoch 各序列都被
            采到；False 保持原行为（每组独立随机采样，可能漏采）。
            两种模式下组内序列都不重复。
        num_groups_per_epoch: 每 epoch 的组数；None 时按数据集大小
            自动估算（len(dataset) // 每组样本数）。
        seed: 采样种子；每个 epoch 实际使用 seed + epoch。
        drop_last: 自动估算组数时是否舍弃凑不满一组的尾部。
        rank / world_size: DDP 进程编号与总数（单卡为 0/1）。

    Raises:
        ValueError: 参数非法，或长度不低于 chunk 时间跨度的序列数
            不足以支撑 streams_per_batch * world_size 条并行流。
    """

    def __init__(self, dataset, streams_per_batch: int, chunk_length: int,
                 temporal_stride: int = 1, coverage_mode: bool = False,
                 num_groups_per_epoch: Optional[int] = None, seed: int = 0,
                 drop_last: bool = True, rank: int = 0, world_size: int = 1):
        if streams_per_batch < 1:
            raise ValueError(f'streams_per_batch must be >= 1, got {streams_per_batch}.')
        if chunk_length < 1:
            raise ValueError(f'chunk_length must be >= 1, got {chunk_length}.')
        if temporal_stride < 1:
            raise ValueError(f'temporal_stride must be >= 1, got {temporal_stride}.')
        if world_size < 1:
            raise ValueError(f'world_size must be >= 1, got {world_size}.')
        if rank < 0 or rank >= world_size:
            raise ValueError(f'rank must be in [0, {world_size - 1}], got {rank}.')
        if not hasattr(dataset, 'sequence_to_indices'):
            raise ValueError('SequenceChunkBatchSampler requires dataset.sequence_to_indices.')

        self.dataset = dataset
        self.streams_per_batch = streams_per_batch
        self.chunk_length = chunk_length
        self.temporal_stride = temporal_stride
        self.coverage_mode = coverage_mode
        # chunk 的时间跨度：按 temporal_stride 取 chunk_length 帧所覆盖的帧数
        self.chunk_span = (chunk_length - 1) * temporal_stride + 1
        self.seed = seed
        self.drop_last = drop_last
        self.rank = rank
        self.world_size = world_size
        self.global_streams = streams_per_batch * world_size
        self.epoch = 0

        # 只有样本数不少于 chunk 时间跨度的序列才能承载一条完整的流
        self.valid_sequences = [
            seq_id for seq_id, indices in dataset.sequence_to_indices.items()
            if len(indices) >= self.chunk_span
        ]
        if len(self.valid_sequences) < self.global_streams:
            raise ValueError(
                f'Need at least {self.global_streams} sequences with >= {self.chunk_span} clips '
                f'(chunk_length={chunk_length} x temporal_stride={temporal_stride}) '
                f'for streams_per_batch={streams_per_batch} and world_size={world_size}, '
                f'but found {len(self.valid_sequences)}. Lower batch_size, chunk span or GPU count.'
            )

        if num_groups_per_epoch is None:
            samples_per_group = self.global_streams * chunk_length
            num_groups_per_epoch = len(dataset) // samples_per_group
            if not drop_last and len(dataset) % samples_per_group != 0:
                num_groups_per_epoch += 1
            num_groups_per_epoch = max(num_groups_per_epoch, 1)
        if num_groups_per_epoch < 1:
            raise ValueError(f'num_groups_per_epoch must be >= 1, got {num_groups_per_epoch}.')

        self.num_groups_per_epoch = num_groups_per_epoch

    def set_epoch(self, epoch: int) -> None:
        """设置当前 epoch（改变随机种子），DDP 下须每个 epoch 调用。"""
        self.epoch = epoch

    def _next_group_seq_ids(self, rng: random.Random, pool: list) -> list:
        """为一个组选出 global_streams 条互不相同的序列。

        coverage_mode 关闭时保持原行为（每组独立随机采样）；开启时从
        epoch 级轮转池 pool 头部消费，池内不足一组则以"剩余序列在前、
        其余序列洗牌补后"的方式续满——剩余与补充不相交，保证组内无
        重复，且每条序列在池的一个完整周期内恰好出现一次。
        """
        if not self.coverage_mode:
            return rng.sample(self.valid_sequences, self.global_streams)

        if len(pool) < self.global_streams:
            leftover = set(pool)
            refill = [seq_id for seq_id in self.valid_sequences if seq_id not in leftover]
            rng.shuffle(refill)
            pool.extend(refill)
        seq_ids = pool[:self.global_streams]
        del pool[:self.global_streams]
        return seq_ids

    def __iter__(self):
        """逐组产出 batch 索引列表，batch 结构见类 docstring 示例。"""
        # 种子含 epoch：每个 epoch 采样不同，但所有 rank 之间完全一致
        rng = random.Random(self.seed + self.epoch)
        # coverage_mode 的序列轮转池，epoch 内跨组共享（rank 间一致）
        pool = []
        for _ in range(self.num_groups_per_epoch):
            # 1) 全局选流：所有 rank 采样出相同的 global_streams 条序列
            seq_ids = self._next_group_seq_ids(rng, pool)
            streams = []
            for seq_id in seq_ids:
                indices = self.dataset.sequence_to_indices[seq_id]
                # 2) 每条流在序列内随机选一个时间跨度 chunk_span 的片段，
                #    按 temporal_stride 间隔取 chunk_length 帧
                start = rng.randint(0, len(indices) - self.chunk_span)
                streams.append(indices[start:start + self.chunk_span:self.temporal_stride])

            # 3) DDP 切片：本 rank 只取属于自己的 streams_per_batch 条流
            local_start = self.rank * self.streams_per_batch
            local_end = local_start + self.streams_per_batch
            local_streams = streams[local_start:local_end]

            # 4) 逐帧产出 batch：同一 batch 是各流的同一时间步
            for offset in range(self.chunk_length):
                yield [stream[offset] for stream in local_streams]

    def __len__(self) -> int:
        """返回每 epoch 产出的 batch 数（组数 x 每组 batch 数），
        即 DataLoader 的 len / 训练循环的 iters_per_epoch。"""
        return self.num_groups_per_epoch * self.chunk_length
