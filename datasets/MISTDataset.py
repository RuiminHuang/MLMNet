"""MIST 多帧红外小目标数据集。

数据组织（root 目录下）：
- <split>.txt: 每行一个序列名（train / val_all / val_hard 三个 split）；
- image/<序列名>/*.png: 各序列的帧图像（RGB）；
- mask/<序列名>/*.png: 与帧同名的二值 mask。

样本构造：对每个序列按帧滑窗，取当前帧及其前 num_inputs-1 帧组成
一个多帧样本，标签为当前帧的 mask；同时建立 sequence_to_indices 等
序列元信息，供 SequenceChunkBatchSampler 与长时序记忆库使用。

返回格式与 NUDTMIRSDTDataset 一致（6 元组），可被 train.py/test.py
无差别消费；数据增强函数来自 utils.data_processing。
"""
import os
from typing import Optional

import torch
import torch.utils.data as Data
import torchvision.transforms as transforms

from torchvision.transforms import InterpolationMode

from natsort import natsorted

from glob import glob

from utils import (
    rgb_loader,
    binary_loader,
    random_flip,
    random_crop,
    random_rotation,
    color_enhance,
    random_pepper,
)

# 默认输入尺寸（H, W）
DEFAULT_IMG_SIZE = [384, 384]
# 帧图像归一化均值/标准差（数据集统计值，三通道相同）
FRAME_MEAN = [0.359, 0.359, 0.359]
FRAME_STD = [0.15, 0.15, 0.15]
# 默认数据增强开关（仅训练 split 生效）
DEFAULT_DATA_AUG = {
    'random_flip': True,
    'random_crop': True,
    'random_rotation': True,
    'color_enhance': False,
    'random_pepper': False,
}


class MISTDataset(Data.Dataset):
    """MIST 多帧数据集：按 split 文件列出的序列构造滑窗多帧样本。

    Args:
        root: 数据集根目录（含 image/、mask/ 与 <split>.txt）。
        num_inputs: 每个样本的输入帧数 T（当前帧及其前 T-1 帧）。
        img_size: 缩放尺寸 [H, W]，默认 DEFAULT_IMG_SIZE。
        frame_padding: True 时序列前 T-1 帧也生成样本（不足处重复首帧），
            False 时从第 T 帧开始。
        data_aug: 数据增强开关字典（仅 split='train' 生效），默认
            DEFAULT_DATA_AUG。
        split: 'train' / 'val_all' / 'val_hard'。
    """

    def __init__(self, root: str, num_inputs: int = 5, img_size: Optional[list] = None,
                 frame_padding: bool = False, data_aug: Optional[dict] = None, split: str = 'train'):
        split_file = os.path.join(root, f'{split}.txt')
        if not os.path.isfile(split_file):
            raise ValueError(
                f"Invalid split '{split}'. It must be 'train', 'val_all' or 'val_hard'.")
        with open(split_file, 'r') as f:
            seq_list = [line.strip() for line in f if line.strip()]

        if img_size is None:
            img_size = list(DEFAULT_IMG_SIZE)
        self.img_size = img_size

        if data_aug is None:
            data_aug = dict(DEFAULT_DATA_AUG)
        self.data_aug = data_aug

        self.num_inputs = num_inputs
        self.split = split

        self._build_frame_groups(root, seq_list, frame_padding)

        # transforms：帧用默认双线性缩放并归一化；
        # mask 必须用 NEAREST 插值缩放以保持严格二值（双线性会产生灰度边缘）
        self.frame_transform = transforms.Compose([
            transforms.Resize(img_size),
            transforms.ToTensor(),
            transforms.Normalize(FRAME_MEAN, FRAME_STD)])
        self.mask_transform = transforms.Compose([
            transforms.Resize(img_size, interpolation=InterpolationMode.NEAREST),
            transforms.ToTensor()])

    def _build_frame_groups(self, root: str, seq_list: list, frame_padding: bool) -> None:
        """滑窗构造多帧样本分组并建立序列元信息。

        填充 5 个实例属性：grouped_frame_paths（每样本的帧路径窗口）、
        grouped_mask_paths（当前帧 mask 路径）、sequence_to_indices、
        index_to_seq_id、index_to_frame_id。

        此前 padding True/False 为两个重复循环，已合并；
        等价性经新旧实现对照脚本验证。

        Raises:
            AssertionError: 某序列帧数少于 num_inputs。
        """
        self.grouped_frame_paths = []
        self.grouped_mask_paths = []
        self.sequence_to_indices = {}
        self.index_to_seq_id = []
        self.index_to_frame_id = []

        for seq in seq_list:
            frame_paths = natsorted(glob(os.path.join(root, 'image', seq, '*.png')))
            mask_paths = natsorted(glob(os.path.join(root, 'mask', seq, '*.png')))
            num_frames = len(frame_paths)
            assert self.num_inputs <= num_frames, \
                f"number of input frames '{self.num_inputs}' exceeds the total number."
            # frame_padding=True 时序列每一帧都作为当前帧（开头不足的历史帧
            # 用首帧填充）；False 时从第 num_inputs 帧起才有完整历史窗口
            start_frame_idx = 0 if frame_padding else self.num_inputs - 1
            for cur_frame_idx in range(start_frame_idx, num_frames):
                frame_window = []
                for frame_offset in range(self.num_inputs - 1, -1, -1):
                    past_frame_idx = cur_frame_idx - frame_offset
                    # max(..., 0)：仅 padding 模式会出现负索引，用首帧代替
                    frame_window.append(frame_paths[max(past_frame_idx, 0)])
                sample_index = len(self.grouped_frame_paths)
                self.grouped_frame_paths.append(frame_window)
                self.grouped_mask_paths.append(mask_paths[cur_frame_idx])
                self.sequence_to_indices.setdefault(seq, []).append(sample_index)
                self.index_to_seq_id.append(seq)
                self.index_to_frame_id.append(cur_frame_idx)

    def __getitem__(self, index: int) -> tuple:
        """读取一个多帧样本。

        Returns:
            六元组 (frames, mask, h, w, name, meta)：
            - frames: [3, T, H, W]，已归一化
            - mask: [1, H, W]，当前帧（最后一帧）的二值标签
            - h, w: 图像尺寸（即 img_size）
            - name: '<序列名>/<帧名>.png'
            - meta: {'seq_id', 'frame_id'}，供长时序记忆库定位序列
        """
        frames = []
        for i in range(self.num_inputs):
            frames.append(rgb_loader(self.grouped_frame_paths[index][i]))
        mask = binary_loader(self.grouped_mask_paths[index])

        # 数据增强仅对训练 split 生效（验证/测试必须确定性读取）
        if self.split == 'train':
            if self.data_aug['random_flip']:
                frames, mask = random_flip(frames, mask)
            if self.data_aug['random_crop']:
                frames, mask = random_crop(frames, mask)
            if self.data_aug['random_rotation']:
                frames, mask = random_rotation(frames, mask)
            if self.data_aug['color_enhance']:
                frames = color_enhance(frames)
            if self.data_aug['random_pepper']:
                mask = random_pepper(mask)

        # 逐帧施加图像变换（ToTensor/Normalize 等）
        for i in range(len(frames)):
            frames[i] = self.frame_transform(frames[i])
        # T 个 (3, H, W) 沿新的时间维堆叠 -> (3, T, H, W)
        frames = torch.stack(frames, dim=1)
        mask = self.mask_transform(mask)

        # 组装样本名 '<序列名>/<帧文件名>'
        mask_path_parts = self.grouped_mask_paths[index].split('/')
        seq_name, frame_filename = mask_path_parts[-2], mask_path_parts[-1]
        name = seq_name + '/' + frame_filename
        meta = {
            'seq_id': self.index_to_seq_id[index],
            'frame_id': self.index_to_frame_id[index],
        }

        return frames, mask, self.img_size[0], self.img_size[1], name, meta

    def __len__(self) -> int:
        """样本总数（滑窗分组后的多帧样本数）。"""
        return len(self.grouped_frame_paths)
