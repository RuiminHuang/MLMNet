"""训练组件构建与训练循环辅助工具。

职责：
- set_optimizer / set_lr_scheduler: 按配置构建优化器与学习率调度器
  （支持的类型见各函数 docstring）；
- update_lr: 每个训练 iter 的学习率更新（调度器步进 + 线性 warm-up）；
- get_current_lr / get_loss_dict / reset_loss_dict: 训练循环中读取
  学习率与损失累积字典的小工具。

由 train.py 的 Trainer 调用；损失累积字典的结构由 losses.build_loss 定义。
"""
from copy import deepcopy
from typing import Tuple

import torch

from utils.yaml_configs import dict_wrapper


def set_optimizer(optim_params, optim_cfg: dict) -> Tuple[torch.optim.Optimizer, float]:
    """根据配置构建优化器。

    Args:
        optim_params: 模型参数迭代器。
        optim_cfg: 配置中的 model.optimizer 字段（type/init_lr 及其余
            透传给优化器构造函数的字段）。

    Returns:
        (optimizer, init_lr) 二元组。
    """
    optim_cfg = deepcopy(optim_cfg)
    optim_type = optim_cfg.pop('type')
    init_lr = optim_cfg.pop('init_lr')
    if optim_type == 'SGD':
        optimizer = torch.optim.SGD(optim_params, lr=init_lr, **optim_cfg)
    elif optim_type == 'Adam':
        optimizer = torch.optim.Adam(optim_params, lr=init_lr, **optim_cfg)
    elif optim_type == 'AdamW':
        optimizer = torch.optim.AdamW(optim_params, lr=init_lr, **optim_cfg)
    elif optim_type == 'Adagrad':
        optimizer = torch.optim.Adagrad(optim_params, lr=init_lr, **optim_cfg)
    else:
        raise NotImplementedError(
            f"Invalid optimizer type '{optim_type}'. Only SGD, Adam, AdamW and Adagrad are supported.")
    return optimizer, init_lr


def set_lr_scheduler(optimizer: torch.optim.Optimizer, total_epochs: int, total_iters: int,
                     lr_sche_cfg: dict) -> Tuple[object, str, int]:
    """根据配置构建学习率调度器。

    Returns:
        (lr_scheduler, step_interval, warmup_iters) 三元组，
        step_interval 为 'epoch' 或 'iter'（调度器步进粒度）。
    """
    warmup_iters = lr_sche_cfg['warmup_iters']
    sche_cfg = deepcopy(lr_sche_cfg['scheduler'])
    lr_sche_type = sche_cfg.pop('type')
    step_interval = sche_cfg.pop('step_interval')
    if step_interval == 'epoch':
        T_max = total_epochs
    elif step_interval == 'iter':
        T_max = total_iters
    else:
        raise ValueError(f"Scheduler step_interval '{step_interval}' error.")

    if lr_sche_type == 'LambdaLR':
        lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda x: (1 - x / total_iters) ** 0.9)
    elif lr_sche_type == 'StepLR':
        lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, **sche_cfg)
    elif lr_sche_type == 'MultiStepLR':
        lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, **sche_cfg)
    elif lr_sche_type == 'CosineAnnealingLR':
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=T_max, **sche_cfg)
    else:
        raise NotImplementedError(
            f"Invalid lr scheduler type '{lr_sche_type}'."
            f' Only LambdaLR, StepLR, MultiStepLR and CosineAnnealingLR are supported.')

    return lr_scheduler, step_interval, warmup_iters


def update_lr(optimizer: torch.optim.Optimizer, init_lr: float, lr_scheduler, step_interval: str,
              warmup_iters: int, cur_iter: int, iter_idx: int) -> None:
    """每个训练 iter 开始时更新学习率（调度器步进 + 线性 warm-up）。

    注意：cur_iter 为全局 iter 计数（从 1 起），iter_idx 为 epoch 内
    索引（从 0 起）；epoch 粒度的调度器仅在每个 epoch 首个 iter 步进。
    """
    if cur_iter > 1:
        if step_interval == 'epoch':
            if iter_idx == 0:
                lr_scheduler.step()
        elif step_interval == 'iter':
            lr_scheduler.step()
        else:
            raise ValueError(f'Scheduler step_interval {step_interval} error.')

    # warm-up 阶段：线性升温学习率会直接覆盖调度器刚设置的值
    # （即 warm-up 优先级高于调度器；warmup_iters=-1 表示不启用）
    if cur_iter <= warmup_iters:
        # 目前仅支持线性 warm-up：lr 从 init_lr/warmup_iters 线性升至 init_lr
        warmup_lr = init_lr / warmup_iters * cur_iter
        for param in optimizer.param_groups:
            param['lr'] = warmup_lr


def get_current_lr(optimizer: torch.optim.Optimizer) -> float:
    """返回第一个参数组的当前学习率。"""
    return optimizer.param_groups[0]['lr']


def reset_loss_dict(loss_dict: dict) -> None:
    """把损失累积字典的所有值清零（原地修改）。"""
    for k in loss_dict.keys():
        loss_dict[k] = 0.


def get_loss_dict(loss_dict: dict) -> dict:
    """取出损失累积值（张量转 Python 标量）并清零原字典。

    注意：有副作用——调用后 loss_dict 被重置，供下一轮累积使用。
    """
    loss_dict_cp = deepcopy(loss_dict)
    reset_loss_dict(loss_dict)
    return dict_wrapper(loss_dict_cp)