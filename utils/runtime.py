"""训练/测试入口共用的运行时辅助函数。

此前 train.py 与 test.py 各自维护一份完全相同的拷贝，现集中于此。

主要内容：
- parse_bool / get_model_core / reset_model_memory: 命令行布尔解析、
  DDP/DataParallel 包装的穿透访问、记忆库清空；
- get_sequence_name / unpack_batch / get_meta_value: batch 解包与
  样本元信息读取（数据集返回格式的适配层）;
- save_pred_visualization: 预测 mask 可视化落盘；
- DummyLogger / DummyTensorboardLogger: DDP 非主进程的空日志器。
"""
import os
from typing import Any, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from utils.file_and_path import make_dir


def parse_bool(value) -> bool:
    """把命令行传入的字符串/布尔值解析为布尔值（'true'/'1'/'yes'/'y' 为真）。"""
    if isinstance(value, bool):
        return value
    return str(value).lower() in ('true', '1', 'yes', 'y')


def get_model_core(model: torch.nn.Module) -> torch.nn.Module:
    """取出被 DataParallel/DDP 包裹的原始模型（未包裹时原样返回）。"""
    return model.module if hasattr(model, 'module') else model


def reset_model_memory(model: torch.nn.Module, seq_ids: Optional[list] = None) -> None:
    """清空模型的长时序记忆库（模型不支持时静默跳过）。

    Args:
        seq_ids: 为 None 时清空全部序列缓存，否则仅清空指定序列。
    """
    model_core = get_model_core(model)
    if hasattr(model_core, 'reset_memory'):
        model_core.reset_memory(seq_ids=seq_ids)


def set_bn_momentum(model: torch.nn.Module, momentum: float) -> None:
    """把模型中所有 BatchNorm 层的 momentum 统一设为给定值。

    序列成块采样下相邻 batch 高度相关，默认 momentum=0.1 会让 running
    stats 被 epoch 末尾的序列组带偏；调小（如 0.01）可把统计平均跨度
    拉长约一个数量级，降低训练/验证的 BN 统计不一致。

    Args:
        model: 目标模型（可为 DDP/DataParallel 包裹后的）。
        momentum: 新的 BN momentum 值。
    """
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.momentum = momentum


def get_sequence_name(name) -> str:
    """从样本名中取出序列名部分（'Sequence47/000123.png' → 'Sequence47'）。

    Args:
        name: 样本名字符串，或 DataLoader 批处理后的字符串列表/元组
            （batch_size=1 时取第一个元素）。

    Returns:
        序列名字符串，用于验证/测试时检测序列切换以清空记忆库。
    """
    sample_name = name[0] if isinstance(name, (list, tuple)) else name
    return str(sample_name).split('/')[0]


def unpack_batch(data) -> Tuple[Any, Any, Any, Any, Any, Any]:
    """把 DataLoader 的 batch 解包为统一的 6 元组。

    数据集返回 (frames, mask, h, w, name, meta)；兼容不含 meta 的
    5 元组旧格式（此时 meta 为 None）。
    """
    if len(data) == 6:
        frames, mask, h, w, name, meta = data
    elif len(data) == 5:
        frames, mask, h, w, name = data
        meta = None
    else:
        raise ValueError(f'Expected a 5- or 6-item batch, got {len(data)} items.')
    return frames, mask, h, w, name, meta


def get_meta_value(meta: Optional[dict], key: str):
    """从 meta 字典中安全取值（meta 为 None 时返回 None）。"""
    if meta is None:
        return None
    return meta.get(key)


def save_pred_visualization(pred: torch.Tensor, name, pred_vis_dir: str) -> None:
    """把预测 logits 经 sigmoid 后保存为 8-bit 灰度图。

    Args:
        pred: 预测 logits，[1, 1, H, W]（只保存 batch 内第一个样本）。
        name: 样本名列表，name[0] 形如 '<序列名>/<帧名>.png'。
        pred_vis_dir: 可视化输出根目录，按序列名建子目录。
    """
    pred_sigmoid = torch.sigmoid(pred)
    final_pred = pred_sigmoid.data.cpu().numpy()[0, 0, :, :]
    mask_pred = Image.fromarray(np.uint8(final_pred * 255))
    save_dir = os.path.join(pred_vis_dir, name[0].split('/')[0])
    make_dir(save_dir)
    mask_pred.save(os.path.join(pred_vis_dir, name[0]))


class DummyLogger(object):
    """DDP 非主进程使用的空日志器（丢弃所有日志调用）。"""

    def info(self, *args, **kwargs) -> None:
        pass

    def warning(self, *args, **kwargs) -> None:
        pass


class DummyTensorboardLogger(object):
    """DDP 非主进程使用的空 TensorBoard 日志器。"""

    def add_scalar(self, *args, **kwargs) -> None:
        pass
