"""文件与实验目录工具：时间戳、目录创建、带时间戳的实验根目录。

实验目录结构约定：logs/<exp_name>/<时间戳>/{checkpoints, pred_vis, tb_log, *.log}
（由 utils.logger.set_logger 调用 make_exp_root 创建）。
"""
import os
import time


def get_time_str() -> str:
    """返回当前时间字符串（YYYYmmdd_HHMMSS），用于实验目录命名。"""
    return time.strftime('%Y%m%d_%H%M%S', time.localtime())


def make_dir(root: str) -> None:
    """创建目录（已存在时静默跳过）。"""
    if not os.path.exists(root):
        os.makedirs(root)


def make_exp_root(root: str) -> str:
    """在 root 下创建以时间戳命名的实验目录并返回其路径。"""
    exp_root = os.path.join(root, get_time_str())
    make_dir(exp_root)
    return exp_root