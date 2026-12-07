"""日志工具：文本日志与 TensorBoard 日志的创建及训练/测试信息格式化输出。

职责：
- set_logger: 训练入口的一站式初始化（创建实验目录、文件+控制台日志、
  TensorBoard writer），由 train.py 的主进程调用；
- log_train_iter_info / log_train_info / log_test_info: 把训练迭代、
  训练 epoch、验证结果格式化写入日志与 TensorBoard。

与其他模块的关系：实验目录由 utils.file_and_path.make_exp_root 生成
并回写进 cfg['train']['exp_root']，供 Trainer 存放 checkpoint 与可视化。
"""
import logging
import os
from typing import Optional, Tuple

from utils.file_and_path import get_time_str, make_exp_root
from utils.yaml_configs import dict2str


def set_tb_logger(log_dir: str) -> 'SummaryWriter':
    """创建 TensorBoard SummaryWriter。

    Args:
        log_dir: TensorBoard 事件文件的输出目录。

    Returns:
        torch.utils.tensorboard.SummaryWriter 实例。
    """
    from torch.utils.tensorboard import SummaryWriter
    tb_logger = SummaryWriter(log_dir=log_dir)
    return tb_logger


def get_root_logger(logger_name: str = 'deepmist', log_level: int = logging.INFO,
                    log_file: Optional[str] = None) -> logging.Logger:
    """获取（或创建）项目根日志器，同时输出到控制台与文件。

    Args:
        logger_name: 日志器名称；同名日志器全局唯一。
        log_level: 日志级别，默认 INFO。
        log_file: 日志文件路径；为 None 时只输出到控制台。

    Returns:
        logging.Logger 实例。
    """
    logger = logging.getLogger(logger_name)
    # 已初始化过则直接复用，防止重复添加 handler 导致日志重复输出
    if logger.hasHandlers():
        return logger

    format_str = '%(asctime)s %(levelname)s: %(message)s'
    logging.basicConfig(format=format_str, level=log_level)
    if log_file is not None:
        file_handler = logging.FileHandler(log_file, 'w')
        file_handler.setFormatter(logging.Formatter(format_str))
        file_handler.setLevel(log_level)
        logger.addHandler(file_handler)
    return logger


def get_env_info() -> str:
    """返回环境版本信息字符串（PyTorch/TorchVision），记录在日志开头。"""
    import torch
    import torchvision
    msg = ('\nVersion Information: '
           f'\n\tPyTorch: {torch.__version__}'
           f'\n\tTorchVision: {torchvision.__version__}')
    return msg


def set_logger(cfg: dict) -> Tuple[logging.Logger, 'SummaryWriter']:
    """训练日志一站式初始化（只应由主进程调用一次）。

    创建带时间戳的实验目录并回写 cfg['train']['exp_root']；
    创建文件日志（记录环境信息与完整配置）与 TensorBoard writer。

    Args:
        cfg: 完整配置字典，需含 cfg['train']['exp_name']。

    Returns:
        (logger, tb_logger) 二元组。
    """
    exp_name = cfg['train']['exp_name']
    exp_root = make_exp_root(os.path.join('./logs', exp_name))
    cfg['train']['exp_root'] = exp_root

    log_file = os.path.join(exp_root, f'train_{exp_name}_{get_time_str()}.log')
    logger = get_root_logger(logger_name='deepmist', log_level=logging.INFO, log_file=log_file)
    logger.info(get_env_info())
    logger.info(dict2str(cfg))
    tb_logger = set_tb_logger(log_dir=os.path.join(exp_root, 'tb_log'))
    return logger, tb_logger


def log_train_iter_info(epoch: int, cur_iter: int, total_iter: int, lr: float,
                        log_interval: int, iter_time: float, train_iter_loss: dict, logger) -> None:
    """记录一个日志间隔内的训练迭代信息（仅文本日志，不写 TensorBoard）。

    Args:
        epoch: 当前 epoch 序号。
        cur_iter: epoch 内的当前迭代序号（从 1 起）。
        total_iter: 每个 epoch 的总迭代数。
        lr: 当前学习率。
        log_interval: 日志间隔（迭代数），仅用于展示耗时口径。
        iter_time: 最近 log_interval 个迭代的总耗时（秒）。
        train_iter_loss: {损失名: 累积值} 字典（最近一个间隔内的累积）。
        logger: 文本日志器。
    """
    message = f'[epoch:{epoch}, iter:{cur_iter}/{total_iter}, lr:{lr:.3e}][time ({str(log_interval)} iters):{iter_time:.3f}]\n'
    for loss_type, loss_value in train_iter_loss.items():
        message += f'[{loss_type}:{loss_value:.6f}]'
    message += '\n'
    logger.info(message)


def log_train_info(epoch: int, lr: float, epoch_time: float, train_loss: dict, logger, tb_logger) -> None:
    """记录一个 epoch 的训练汇总（文本日志 + TensorBoard train_losses/*）。

    Args:
        epoch: 当前 epoch 序号。
        lr: 当前学习率。
        epoch_time: 本 epoch 总耗时（秒）。
        train_loss: {损失名: 整 epoch 累积值} 字典。
        logger: 文本日志器。
        tb_logger: TensorBoard writer。
    """
    message = f'[epoch:{epoch}, lr:{lr:.3e}][time (epoch):{epoch_time:.3f}]\n'
    for loss_type, loss_value in train_loss.items():
        message += f'[{loss_type}:{loss_value:.6f}]'
        tb_logger.add_scalar(f'train_losses/{loss_type}', loss_value, epoch)
    message += '\n'
    logger.info(message)


def log_test_info(epoch: int, test_loss: Optional[dict], mIoU: float, nIoU: float, PD: float, FA: float,
                  tp_rate: float, fp_rate: float, AUC: float, precision: float, recall: float,
                  f_score: float, logger, tb_logger, partition: str) -> None:
    """记录一次验证/测试结果。

    Args:
        epoch: 当前 epoch 序号。
        test_loss: {损失名: 累积值} 字典；partition 非 'all' 时传 None。
        mIoU/nIoU/PD/FA/tp_rate/fp_rate/AUC/precision/recall/f_score:
            由 metrics.summarize_metrics 汇总的各标量指标
            （*_05 取值，即 0.5 阈值处）。
        logger: 文本日志器。
        tb_logger: TensorBoard writer。
        partition: 评测子集名：'all'（写损失与 test_metrics/* 到
            TensorBoard）或 'hard'（仅文本日志）。
    """
    message = ''
    if partition == 'all':
        for loss_type, loss_value in test_loss.items():
            message += f'[{loss_type}:{loss_value:.6f}]'
            tb_logger.add_scalar(f'test_losses/{loss_type}', loss_value, epoch)
        tb_logger.add_scalar(f'test_metrics/mIoU', mIoU, epoch)
        tb_logger.add_scalar(f'test_metrics/nIoU', nIoU, epoch)
        tb_logger.add_scalar(f'test_metrics/PD', PD, epoch)
        tb_logger.add_scalar(f'test_metrics/FA', FA, epoch)
        tb_logger.add_scalar(f'test_metrics/tp_rate', tp_rate, epoch)
        tb_logger.add_scalar(f'test_metrics/fp_rate', fp_rate, epoch)
        tb_logger.add_scalar(f'test_metrics/AUC', AUC, epoch)
        tb_logger.add_scalar(f'test_metrics/precision', precision, epoch)
        tb_logger.add_scalar(f'test_metrics/recall', recall, epoch)
        tb_logger.add_scalar(f'test_metrics/f_score', f_score, epoch)
    message += f'\n[{partition}][mIoU:{mIoU:.5f}][nIoU:{nIoU:.5f}][PD:{PD:.5f}][FA:{FA:.5e}][tp_rate:{tp_rate:.5f}][fp_rate:{fp_rate:.5f}][AUC:{AUC:.5f}]' \
               f'[precision:{precision:.5f}][recall:{recall:.5f}][f_score:{f_score:.5f}]\n'
    logger.info(message)