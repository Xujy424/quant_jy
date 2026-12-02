"""因子与数据源契约：取数、计算分离，不包含因子预处理。"""
from abc import ABC, abstractmethod
from dataclasses import is_dataclass, replace
from typing import Generic, TypeVar
import numpy as np

P = TypeVar("P")
D = TypeVar("D")


class DataSource(ABC, Generic[P, D]):
    """数据源基类，可接入本地文件、数据库或远程接口。

    子类提供 axis（遵循 DataPool.axis 契约）并实现 fetch。
    自建连接可覆盖 close 释放；共享连接由调用方管理。
    """

    @abstractmethod
    def fetch(self, asof, params: P) -> D:
        """获取截至 asof 时点可得的数据，返回计算所需的任意对象。"""

    def close(self):
        """释放本数据源拥有的资源；默认无操作。"""

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class DataPoolSource(DataSource):
    """复用已有 DataPool；子类仅需实现 fetch。

    owns_pool=False 时不关闭外部共享的 DataPool。
    """

    def __init__(self, pool, *, owns_pool=False):
        self.pool = pool
        self.axis = pool.axis
        self.owns_pool = owns_pool

    def close(self):
        if self.owns_pool:
            self.pool.close()


class FactorBase(ABC, Generic[P, D]):
    """新因子继承此类实现 compute；参数建议使用冻结 dataclass。"""
    name: str

    def __init__(self, source: DataSource[P, D], params: P):
        self.source = source
        self.params = params

    @abstractmethod
    def compute(self, data: D, params: P) -> np.ndarray:
        """返回与 axis.ticks 对齐的一维原始值，不负责取数或保存。"""

    def calculate(self, asof, *, params=None):
        """使用同一组参数取数和计算，不修改实例的默认参数。"""
        active = self.params if params is None else params
        values = np.asarray(self.compute(self.source.fetch(asof, active), active), dtype=np.float32)
        axis = self.source.axis
        if values.shape != (axis.tick_count,):
            raise ValueError(f"{self.name}: 结果形状 {values.shape}，期望 {(axis.tick_count,)}")
        return values

    def override(self, **changes):
        """生成临时参数，未知字段及参数合法性由 dataclass 校验。"""
        if not is_dataclass(self.params) or isinstance(self.params, type):
            raise TypeError("字典覆盖要求 params 为 dataclass 实例，也可直接传入完整 params")
        return replace(self.params, **changes)
