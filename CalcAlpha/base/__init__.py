"""原始因子计算框架：取数、计算、存储相互独立。"""
from .core import DataSource, DataPoolSource, FactorBase
def run_history(*args, **kwargs):
    """延迟导入历史运行器。"""
    from .run import run_history as execute
    return execute(*args, **kwargs)

__all__ = ["DataSource", "DataPoolSource", "FactorBase", "run_history"]
