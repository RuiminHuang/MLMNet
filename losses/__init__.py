"""losses 包：损失注册表与按配置组装损失的工厂函数。

build_loss 读取配置中的 model.loss 字段，实例化各损失并生成配套的
损失累积统计字典（供 train.py 记录逐 iter/epoch/验证损失）。
"""
from copy import deepcopy

import torch.nn as nn

from losses.loss_basic import SoftIoULoss, DiceLoss, BceLoss, L1Loss

# 损失类型名 → 实现类 的注册表；新增损失时在此登记即可
LOSS_REGISTRY = {
    'SoftIoULoss': SoftIoULoss,
    'DiceLoss': DiceLoss,
    'BceLoss': BceLoss,
    'L1Loss': L1Loss,
}


def build_loss(loss_cfg: dict) -> tuple:
    """根据配置构建全部损失函数及配套的统计字典。

    Args:
        loss_cfg: 配置中的 model.loss 字段，含 num_preds 与若干 loss_* 子项。

    Returns:
        五元组 (loss_fn, loss_weight, train_loss, train_iter_loss, test_loss)：
        - loss_fn: {损失类型名: 损失实例}
        - loss_weight: {损失类型名: 权重列表}；按 num_preds 展开
          （用于深监督时对每个预测头单独加权）
        - train_loss/train_iter_loss/test_loss: 损失累积字典，键带
          '_<预测头索引>' 后缀
    """
    loss_cfg = deepcopy(loss_cfg)
    num_preds = loss_cfg.pop('num_preds')
    loss_fn = {}
    loss_weight = {}
    train_loss = {}
    train_iter_loss = {}
    test_loss = {}
    for loss in loss_cfg:
        loss_type = loss_cfg[loss]['type']
        loss_fn[loss_type] = choose_loss(loss_cfg[loss])
        loss_weight[loss_type] = loss_cfg[loss]['weight']
        if not isinstance(loss_weight[loss_type], (tuple, list)):
            loss_weight[loss_type] = [loss_weight[loss_type]] * num_preds
        assert len(loss_weight[loss_type]) == num_preds
        stat_keys = [loss_type + '_' + str(idx) for idx in range(num_preds)]
        for key in stat_keys:
            train_loss[key] = 0.
            train_iter_loss[key] = 0.
            test_loss[key] = 0.
    assert len(loss_fn) > 0
    return loss_fn, loss_weight, train_loss, train_iter_loss, test_loss


def choose_loss(sub_loss_cfg: dict) -> nn.Module:
    """按 type 字段实例化单个损失（其余字段透传给构造函数）。"""
    sub_loss_cfg = deepcopy(sub_loss_cfg)
    loss_type = sub_loss_cfg.pop('type')
    sub_loss_cfg.pop('weight')
    if loss_type not in LOSS_REGISTRY:
        raise NotImplementedError(
            f"Invalid loss type '{loss_type}'. Only {', '.join(LOSS_REGISTRY)} are supported.")
    return LOSS_REGISTRY[loss_type](**sub_loss_cfg)
