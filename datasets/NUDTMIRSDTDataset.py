"""NUDT-MIRSDT 红外小目标序列数据集。

数据组织（root 目录下）：
- train.txt / test.txt: 每行一个样本的相对路径，形如
  'Sequence47/Mix/000123.mat'；
- 每个 .mat 文件的 'Mix' 键存放一段灰度帧序列 (T_all, H, W)，
  样本取其最后 NUM_INPUT_FRAMES 帧作为模型输入；
- 标签在同序列的 masks/（完整分割 mask，全监督）或
  masks_centroid/（仅目标质心点，弱监督）目录下的同名 .png。

主要成员：
- TrainDataset / ValDataset: 训练/测试集（构造签名不同，读取逻辑
  共用基类 _NUDTMIRSDTBase）；ValDataset 支持 'lSCR' 困难子集；
- parse_sample_info / build_sequence_metadata: 序列元信息构建，
  供 SequenceChunkBatchSampler 与长时序记忆库使用。

与 MISTDataset 的返回格式一致（6 元组），可被 train.py/test.py 无差别消费。
"""
import os
from typing import Tuple

import numpy as np
import scipy.io as scio
import torch
from PIL import Image
from torch.utils.data import Dataset

# 画布尺寸：不足 384x384 的样本补零到该尺寸，超出部分裁剪
IMG_SIZE = 384
# 训练集全局灰度均值/标准差（数据集统计值，用于输入归一化）
TRAIN_MEAN = 105.4025
TRAIN_STD = 26.6452
# 模型单次输入的帧数：取 .mat 序列的最后 5 帧
NUM_INPUT_FRAMES = 5
# 低信杂比（SCR < 1）的困难测试序列编号，构成 lSCR 评测子集
LSCR_SEQUENCES = [47, 56, 59, 76, 92, 101, 105, 119]


def parse_sample_info(sample_path: str, fallback_frame_id: int) -> Tuple[str, int]:
    """从样本相对路径解析 (seq_id, frame_id)。

    路径形如 'Sequence47/Mix/000123.mat'；帧名非数字时用 fallback_frame_id。
    """
    path_parts = str(sample_path).replace('\\', '/').split('/')
    seq_id = path_parts[0]
    frame_name = os.path.splitext(path_parts[-1])[0]
    try:
        frame_id = int(frame_name)
    except ValueError:
        frame_id = fallback_frame_id
    return seq_id, frame_id


def build_sequence_metadata(imgs_arr) -> Tuple[dict, list, list]:
    """为样本列表建立序列元信息（供 SequenceChunkBatchSampler 与记忆库使用）。

    Returns:
        (sequence_to_indices, index_to_seq_id, index_to_frame_id)：
        sequence_to_indices 中每个序列的样本索引已按帧号升序排列。
    """
    sequence_items = {}
    index_to_seq_id = []
    index_to_frame_id = []

    for index, sample_path in enumerate(imgs_arr):
        seq_id, frame_id = parse_sample_info(sample_path, fallback_frame_id=index)
        index_to_seq_id.append(seq_id)
        index_to_frame_id.append(frame_id)
        sequence_items.setdefault(seq_id, []).append((frame_id, index))

    sequence_to_indices = {}
    for seq_id, items in sequence_items.items():
        sequence_to_indices[seq_id] = [index for _, index in sorted(items)]

    return sequence_to_indices, index_to_seq_id, index_to_frame_id


class _NUDTMIRSDTBase(Dataset):
    """NUDT-MIRSDT 训练/验证集的公共实现。

    此前 TrainDataset 与 ValDataset 各自维护一份完全相同的 __getitem__，
    现统一到本基类；子类只负责决定读取哪个 split 文件。
    """

    def _init_samples(self, txt, dataset_cfg: dict) -> None:
        """初始化样本列表与序列元信息（两个子类构造的公共部分）。"""
        self.imgs_arr = txt
        self.sequence_to_indices, self.index_to_seq_id, self.index_to_frame_id = build_sequence_metadata(self.imgs_arr)
        self.full_supervision = dataset_cfg['full_supervision']
        self.train_mean = TRAIN_MEAN
        self.train_std = TRAIN_STD

    def _load_mix_frames(self, mix_path: str) -> torch.Tensor:
        """读取并预处理输入帧，返回 (3, NUM_INPUT_FRAMES, H, W) 张量。"""
        # 读取 Mix 多帧数据（.mat 文件中键 'Mix' 为整段序列的灰度堆叠）
        mat_data = scio.loadmat(mix_path)
        mix_array = mat_data.get('Mix')
        mix_array = mix_array.astype(np.float32)

        # Mix 预处理：按训练集统计量做标准化
        mix_array = (mix_array - self.train_mean) / self.train_std
        mix_tensor = torch.from_numpy(mix_array)

        # (T_all, H, W) -> (1, T, H, W)：取序列最后 T=NUM_INPUT_FRAMES 帧
        mix_frames = torch.unsqueeze(mix_tensor[-NUM_INPUT_FRAMES:, :, :], 0)
        # (1, T, H, W) -> (3, T, H, W)：单通道灰度复制成 3 通道适配 RGB 编码器
        return mix_frames.repeat(3, 1, 1, 1)

    def _resolve_target_path(self, mix_path: str) -> str:
        """由 Mix 路径导出标签路径：全监督用完整分割 mask，弱监督用质心点标注。"""
        target_path = mix_path.replace('.mat', '.png')
        if self.full_supervision:
            return target_path.replace('Mix', 'masks')
        return target_path.replace('Mix', 'masks_centroid')

    @staticmethod
    def _pad_to_canvas(mix_frames: torch.Tensor, label_array: np.ndarray,
                       label_h: int, label_w: int) -> tuple:
        """非标准尺寸样本对齐到 IMG_SIZE 画布。

        小于画布则右/下补零，大于画布则裁剪；返回的 label_h/label_w
        是裁剪后的有效尺寸，评测时据此裁回。

        Returns:
            (padded_mix_frames, target_mask, label_h, label_w)。
        """
        label_h, label_w = min(label_h, IMG_SIZE), min(label_w, IMG_SIZE)
        [channels, num_frames, mix_h, mix_w] = np.shape(mix_frames)
        mix_h, mix_w = min(mix_h, IMG_SIZE), min(mix_w, IMG_SIZE)

        # 零画布 + 左上角贴原图，实现 '补零到 IMG_SIZE' 与 '裁剪超出部分' 二合一
        padded_label_array = np.zeros([IMG_SIZE, IMG_SIZE])
        padded_label_array[0:label_h, 0:label_w] = label_array[0:label_h, 0:label_w]
        label_tensor = torch.from_numpy(padded_label_array)
        target_mask = torch.unsqueeze(label_tensor, 0)  # (H, W) -> (1, H, W)
        padded_mix_frames = torch.zeros([channels, num_frames, IMG_SIZE, IMG_SIZE])
        padded_mix_frames[0:channels, 0:num_frames, 0:mix_h, 0:mix_w] = mix_frames[0:channels, 0:num_frames, 0:mix_h, 0:mix_w]
        return padded_mix_frames, target_mask, label_h, label_w

    def __getitem__(self, index: int) -> tuple:
        """读取一个多帧样本。

        Returns:
            六元组 (mix_frames, target_mask, label_h, label_w, name, meta)：
            - mix_frames: 输入帧，[3, NUM_INPUT_FRAMES, IMG_SIZE, IMG_SIZE]
              （单通道复制成 3 通道，已按 TRAIN_MEAN/TRAIN_STD 归一化）
            - target_mask: 目标 mask，[1, H, W]（不足画布时补零到 IMG_SIZE）
            - label_h, label_w: 原始标签的有效高宽（用于评测时裁回原尺寸）
            - name: '<序列名>/<帧名>.png'
            - meta: {'seq_id', 'frame_id'}，供长时序记忆库定位序列
        """
        mix_path = os.path.join(self.root, self.imgs_arr[index])

        mix_frames = self._load_mix_frames(mix_path)

        target_path = self._resolve_target_path(mix_path)
        label_array = Image.open(target_path)
        # 像素值 uint8 {0, 255} -> float32 {0., 1.}
        label_array = np.array(label_array, dtype=np.float32) / 255.0

        # 组装样本名 '<序列名>/<帧名>.png'
        target_path_parts = target_path.split('/')
        name = target_path_parts[-3] + '/' + target_path_parts[-1]
        meta = {
            'seq_id': self.index_to_seq_id[index],
            'frame_id': self.index_to_frame_id[index],
        }

        [label_h, label_w] = np.shape(label_array)
        if label_h == IMG_SIZE and label_w == IMG_SIZE:
            # 标准尺寸分支：绝大多数样本为 384x384，直接补通道维返回
            label_tensor = torch.from_numpy(label_array)
            target_mask = torch.unsqueeze(label_tensor, 0)  # (H, W) -> (1, H, W)
            return mix_frames, target_mask, label_h, label_w, name, meta

        # 非标准尺寸分支：对齐到 IMG_SIZE 画布后返回
        padded_mix_frames, target_mask, label_h, label_w = \
            self._pad_to_canvas(mix_frames, label_array, label_h, label_w)
        return padded_mix_frames, target_mask, label_h, label_w, name, meta

    def __len__(self) -> int:
        """样本总数（split 文件列出的 .mat 帧数）。"""
        return len(self.imgs_arr)


class TrainDataset(_NUDTMIRSDTBase):
    """NUDT-MIRSDT 训练集（样本列表来自 train.txt）。

    Args:
        dataset_cfg: 配置中的 dataset 字段，需含 root（数据集根目录）
            与 full_supervision（True 用完整 mask，False 用质心弱监督）。
    """

    def __init__(self, dataset_cfg: dict):
        self.root = dataset_cfg['root']
        txtpath = os.path.join(self.root, 'train.txt')
        txt = np.atleast_1d(np.loadtxt(txtpath, dtype=bytes).astype(str))
        self._init_samples(txt, dataset_cfg)


class ValDataset(_NUDTMIRSDTBase):
    """NUDT-MIRSDT 测试集（样本列表来自 test.txt）。

    Args:
        dataset_cfg: 同 TrainDataset。
        split: 'all'（全部测试序列）或 'lSCR'（仅低信杂比困难序列，
            见 LSCR_SEQUENCES）。

    Raises:
        ValueError: split 不是 'all'/'lSCR'。
    """

    def __init__(self, dataset_cfg: dict, split: str = 'all'):
        self.root = dataset_cfg['root']
        txtpath = os.path.join(self.root, 'test.txt')
        txt = np.atleast_1d(np.loadtxt(txtpath, dtype=bytes).astype(str))

        if split == 'all':
            pass
        elif split == 'lSCR':
            # 按序列编号过滤：只保留路径中含 'Sequence<编号>' 的样本
            filtered_paths = []
            for seq in LSCR_SEQUENCES:
                filtered_paths.extend([path for path in txt if f'Sequence{seq}' in path])
            txt = np.array(filtered_paths)
        else:
            raise ValueError(f"Invalid split '{split}'. It must be 'all' or 'lSCR'.")

        self._init_samples(txt, dataset_cfg)
