"""解析评估入口所需的策略工厂和参数。"""

from collections.abc import Callable
from importlib import import_module
import json
from pathlib import Path

from simulator import Policy


def resolve_factory(spec: str) -> Callable:
    module, _, name = spec.partition(":")
    if not module or not name.isidentifier():
        raise ValueError("策略工厂使用 模块:名称 格式")
    factory = getattr(import_module(module), name)
    if not callable(factory):
        raise TypeError(f"{spec} 不是可调用的策略工厂")
    return factory


def policy_options(encoded: str) -> dict:
    options = json.loads(encoded)
    if not isinstance(options, dict) or "checkpoint" in options:
        raise ValueError("--policy-options 必须为 JSON 对象，权重路径使用 --checkpoint")
    return options


def build_policy(factory: Callable[..., Policy], checkpoint: Path | None, **options) -> Policy:
    """加载 Torch 类的 state_dict，或将权重路径交给自定义构造函数。"""
    import torch

    if isinstance(factory, type) and issubclass(factory, torch.nn.Module):
        model = factory(**options)
        if checkpoint is not None:
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        return model.eval()
    return factory(**options) if checkpoint is None else factory(checkpoint=checkpoint, **options)
