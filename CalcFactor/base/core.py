"""因子基类：本地数据直接读取，外部数据通过 fetch 获取。"""
from abc import ABC, abstractmethod
from pathlib import Path
from contextlib import contextmanager
import numpy as np



class FactorBase(ABC):
    """继承后实现 calculate；需要外部数据时再实现 fetch。

    所有因子统一使用 localdata.axis，包括通过 fetch 获取外部数据的因子。
    外部资源由调用方管理。
    """
    name: str

    def __init__(self, params, *, localdata, connection=None):
        self.params = params
        self.localdata = localdata
        self.connection = connection
        if getattr(localdata, "axis", None) is None:
            raise ValueError("localdata 必须提供 axis")

    @property
    def axis(self):
        """统一引用本地数据轴，避免另行维护一份坐标轴。"""
        return self.localdata.axis

    def fetch(self, asof, params):
        """获取聚源等外部数据；本地因子无需覆盖，默认返回 None。

        返回值会作为 external 传给 calculate；查询应限制截至 asof 可得。
        """
        return None

    @abstractmethod
    def calculate(self, asof, params, external=None):
        """计算原始值，可直接用 self.localdata.read 读取本地数据。

        external 为 fetch 的结果；返回按 axis.ticks 排列的一维数组。
        """

    def __call__(self, asof, *, params=None, save=False,
                 folder="factor_pool", output_name=None):
        """通过 factor(asof) 调用：依次取数、计算、校验输出。

        save=True 时按完整轴写入本地，预留列补 NaN。始终返回有效股票数组。
        调用已有实例，不重新实例化；批量保存使用 run_history 减少文件映射。
        """
        params = self.params if params is None else params
        external = self.fetch(asof, params)
        values = np.asarray(self.calculate(asof, params, external), dtype=np.float32)
        if values.shape != (self.axis.tick_count,):
            raise ValueError(f"{self.name}: 输出形状 {values.shape}，期望 {(self.axis.tick_count,)}")
        if save:
            row = self.axis.date_position(asof)
            path = Path(self.localdata.root) / self.localdata.asset / folder / f"{output_name or self.name}.bin"
            with factor_matrix(path, self.axis) as matrix:
                matrix[row, :self.axis.tick_count] = values
        return values

    
@contextmanager
def factor_matrix(path, axis):
    """文件不存在则创建，存在则更新；退出时将修改刷到磁盘。"""
    path = Path(path)
    shape = (len(axis.full_dates), len(axis.full_ticks))
    exists = path.exists()
    dtype = np.dtype("float32")
    if exists and path.stat().st_size != shape[0] * shape[1] * dtype.itemsize:
        raise ValueError("文件大小与完整数据轴不一致")
    path.parent.mkdir(parents=True, exist_ok=True)
    matrix = np.memmap(path, dtype=dtype, mode="r+" if exists else "w+", shape=shape)
    try:
        if not exists:
            matrix[:] = np.nan
        yield matrix
    finally:
        matrix.flush()
        del matrix
