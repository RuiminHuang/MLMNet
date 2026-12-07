"""models 包：模型工厂与统一前向入口。

build_model 按配置的 name 字段实例化模型（当前仅 MLMNet）；
run_model 为训练/测试循环提供统一的前向调用（sequence batching
模式除外，其需携带序列信息直接调用模型，见 train.py _forward_train）。
"""
from copy import deepcopy

# 导入模块而非类：若在此绑定类名 MLMNet，会遮蔽同名子包 models.MLMNet
from models.MLMNet import model_MLMNet


def build_model(model_cfg: dict) -> tuple:
    """根据配置构建模型。

    Args:
        model_cfg: 配置中的 model.network 字段（name 决定模型类型，
            其余字段透传给模型构造函数）。

    Returns:
        (model, model_name) 二元组。
    """
    model_cfg = deepcopy(model_cfg)
    model_name = model_cfg.pop('name')
    # 模型分支（当前仅 MLMNet，后续新模型在此扩展）
    if model_name == 'MLMNet':
        model = model_MLMNet.MLMNet(**model_cfg)
    else:
        raise NotImplementedError(f"Invalid model name '{model_name}'.")
    return model, model_name


def run_model(model, model_name: str, frames):
    """按模型名执行前向。"""
    # 模型分支（当前仅 MLMNet，后续新模型在此扩展）
    if model_name != 'MLMNet':
        raise NotImplementedError(f"Invalid model name '{model_name}'.")
    return model(frames)
