"""运行环境初始化：随机种子与可见 GPU 设置。

set_seed 必须在构建模型/数据前调用以保证可复现；
init_env 必须在任何 CUDA 调用之前执行才能生效。
"""
import torch
import random
import numpy as np
import os



def set_seed(seed: int, cuda_deterministic: bool = True) -> None:
    """固定 python/numpy/torch 的随机种子。

    Args:
        cuda_deterministic: True 时启用 cudnn 确定性模式（可复现但较慢），
            False 时启用 cudnn benchmark（更快但不可严格复现）。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if cuda_deterministic:
        # 较慢，但结果可复现
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        # 较快，但不可严格复现
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True



def init_env(gpu_ids: str) -> None:
    """通过 CUDA_VISIBLE_DEVICES 限定可见 GPU（须在首次 CUDA 调用前执行）。"""
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu_ids