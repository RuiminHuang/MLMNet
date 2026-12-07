"""datasets 包：数据集工厂与带预取的 DataLoader。

build_dataset 按配置的 name 字段选择 MIST / NUDT-MIRSDT 数据集；
两个数据集的 __getitem__ 返回统一的 6 元组
(frames, mask, h, w, name, meta)，供 train.py/test.py 无差别消费。
"""
from copy import deepcopy

from datasets.MISTDataset import MISTDataset
from datasets.SequenceChunkBatchSampler import SequenceChunkBatchSampler
import datasets.NUDTMIRSDTDataset as NUDTMIRSDTDataset

from torch.utils.data import DataLoader
from prefetch_generator import BackgroundGenerator


def build_dataset(dataset_cfg: dict, mode: str = 'train') -> tuple:
    """根据配置构建数据集。

    Args:
        dataset_cfg: 配置中的 dataset 字段（name 决定数据集类型，
            其余字段透传给数据集构造函数）。
        mode: 'train' 返回 (train, val, val_hard) 三元组；
              'val' 返回 (val, val_hard) 二元组。
    """
    dataset_cfg = deepcopy(dataset_cfg)
    dataset_name = dataset_cfg.pop('name')
    if dataset_name == 'MIST':
        train_dataset = MISTDataset(**dataset_cfg, split='train')
        val_dataset = MISTDataset(**dataset_cfg, split='val_all')
        val_hard_dataset = MISTDataset(**dataset_cfg, split='val_hard')
    elif dataset_name == 'NUDT-MIRSDT':
        train_dataset = NUDTMIRSDTDataset.TrainDataset(dataset_cfg)
        val_dataset = NUDTMIRSDTDataset.ValDataset(dataset_cfg, split='all')
        val_hard_dataset = NUDTMIRSDTDataset.ValDataset(dataset_cfg, split='lSCR')
    else:
        raise NotImplementedError(
            f"Invalid dataset name '{dataset_name}'. Only MIST and NUDT-MIRSDT are supported.")

    if mode == 'train':
        return train_dataset, val_dataset, val_hard_dataset
    elif mode == 'val':
        return val_dataset, val_hard_dataset
    else:
        raise ValueError(f"Invalid mode '{mode}'. It must be 'train' or 'val'.")


class DataLoaderX(DataLoader):
    """带后台预取的 DataLoader：用独立线程提前加载下一个 batch，提升吞吐。

    注意：预取只改变加载时机，不改变 batch 内容与顺序。
    """

    def __iter__(self):
        """把父类迭代器包进后台预取生成器。"""
        return BackgroundGenerator(super().__iter__())
