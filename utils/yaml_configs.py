"""YAML 配置读取与字典格式化工具。

职责：
- ordered_yaml: 提供保持键序的 YAML Loader/Dumper（配置字段顺序
  影响损失字典等的构建顺序，必须保序）；
- dict2str: 把配置字典格式化为缩进文本，供日志记录完整配置；
- dict_wrapper: 把值为 0 维张量的字典转为 Python 标量字典。

train.py/test.py 读取 configs/*.yaml 时统一使用 ordered_yaml。
"""
import yaml
from collections import OrderedDict
from typing import Tuple


def ordered_yaml() -> Tuple[type, type]:
    """构造支持 OrderedDict 的 YAML Loader 与 Dumper。

    默认的 yaml.load 在旧版 Python/PyYAML 下不保证映射键序；此处把
    YAML 映射节点绑定到 OrderedDict，保证配置文件中字段的书写顺序
    被完整保留（例如 loss_1/loss_2 的构建顺序）。

    Returns:
        (Loader, Dumper) 二元组；优先使用 C 实现（更快），
        不可用时回退到纯 Python 实现。
    """
    try:
        from yaml import CDumper as Dumper
        from yaml import CLoader as Loader
    except ImportError:
        from yaml import Dumper, Loader

    _mapping_tag = yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG

    def dict_representer(dumper, data):
        """序列化：把 OrderedDict 按普通 mapping 写出（保持键序）。"""
        return dumper.represent_dict(data.items())

    def dict_constructor(loader, node):
        """反序列化：把 YAML mapping 解析为 OrderedDict（保持键序）。"""
        return OrderedDict(loader.construct_pairs(node))

    Dumper.add_representer(OrderedDict, dict_representer)
    Loader.add_constructor(_mapping_tag, dict_constructor)
    return Loader, Dumper


def dict2str(opt: dict, indent_level: int = 1) -> str:
    """把（嵌套）配置字典格式化为带缩进的多行字符串，用于日志打印。

    Args:
        opt: 配置字典（值可以是嵌套 dict）。
        indent_level: 当前缩进层级（递归内部使用），默认 1。

    Returns:
        格式化后的字符串，嵌套 dict 以 'key:[ ... ]' 块状缩进展示。
    """
    msg = '\n'
    for k, v in opt.items():
        if isinstance(v, dict):
            msg += ' ' * (indent_level * 2) + k + ':['
            msg += dict2str(v, indent_level + 1)
            msg += ' ' * (indent_level * 2) + ']\n'
        else:
            msg += ' ' * (indent_level * 2) + k + ': ' + str(v) + '\n'
    return msg


def dict_wrapper(inp_dict: dict) -> dict:
    """把值为 0 维张量的字典转换为 Python 标量字典。

    Args:
        inp_dict: {key: 0 维 torch.Tensor}；值必须支持 .item()
            （多元素张量会抛 RuntimeError）。

    Returns:
        {key: float/int} 新字典（不修改原字典）。
    """
    out_dict = {}
    for k, v in inp_dict.items():
        out_dict[k] = v.item()
    return out_dict