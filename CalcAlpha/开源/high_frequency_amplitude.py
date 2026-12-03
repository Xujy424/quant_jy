"""《高频振幅因子的内部切割》：第 4、8、10、11 页的最终合成因子。

分钟振幅为 high/low-1。十日价格切割取 25%，日内收益切割取 20%。
日内因子的十日均值、标准差先截面标准化等权合成，再与价格切割
因子标准化等权合成。这是因子定义本身，不是额外预处理。
约定：有效分钟按数量向上取整，并列时按时间排序；标准差 ddof=0。
本地 241 格分钟轴的第 0 格为 09:30，默认从第 1 格开始取连续交易分钟。
跨日价格使用本地分钟收盘价；如需复权，应提供一致复权的分钟字段。
"""
from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from CalcAlpha.base.core import FactorBase
from CalcAlpha.base.run import run_history


@dataclass(frozen=True)
class AmplitudeConfig:
    lookback_days: int = 10
    price_fraction: float = 0.25
    return_fraction: float = 0.20
    first_minute: int = 1

    def __post_init__(self):
        if self.lookback_days < 2 or self.first_minute < 1:
            raise ValueError("窗口至少两天，first_minute 至少为 1")
        if not 0 < self.price_fraction <= 0.5 or not 0 < self.return_fraction <= 0.5:
            raise ValueError("切割比例须在 (0, 0.5] 内")


def _zscore(values):
    """只在有限值上做截面标准化；常数截面无法产生有效分数。"""
    result = np.full_like(values, np.nan, dtype=float)
    valid = np.isfinite(values)
    if valid.sum() > 1:
        std = values[valid].std()
        if std > 0:
            result[valid] = (values[valid] - values[valid].mean()) / std
    return result


def _cut(amplitude, key, fraction):
    """每只股票按 key 选最高、最低的一段，返回两段振幅均值之差。"""
    valid = np.isfinite(amplitude) & np.isfinite(key)
    count = valid.sum(axis=0)
    size = np.maximum(1, np.ceil(count * fraction).astype(int))
    order = np.argsort(np.where(valid, key, np.inf), axis=0, kind="stable")
    sorted_values = np.take_along_axis(np.where(valid, amplitude, 0.), order, axis=0)
    rank = np.arange(len(amplitude))[:, None]
    low = (sorted_values * (rank < size)).sum(axis=0) / size
    high = (sorted_values * ((rank >= count - size) & (rank < count))).sum(axis=0) / size
    return np.where(count > 0, high - low, np.nan)


class HighFrequencyAmplitude(FactorBase):
    name = "ky_high_frequency_amplitude"

    def __init__(self, params, *, localdata, connection=None):
        super().__init__(params, localdata=localdata, connection=connection)
        self._days = {}
        self._config = None

    def calculate(self, asof, params, external=None):
        end = self.axis.date_position(asof)
        start = end - params.lookback_days + 1
        if start < 0:
            return np.full(self.axis.tick_count, np.nan)
        if params != self._config:
            self._days.clear()
            self._config = params
        for day in list(self._days):
            if not start <= day <= end:
                del self._days[day]
        for day in range(start, end + 1):
            if day in self._days:
                continue
            close, high, low, volume = [np.asarray(self.localdata.read(
                f"m_essentials/{field}", day), dtype=float)
                for field in ("close", "high", "low", "volume")]
            first = params.first_minute
            valid = (np.isfinite(high) & np.isfinite(low) & (low > 0)
                     & (high >= low) & np.isfinite(volume) & (volume > 0))
            amplitude = np.divide(high, low, out=np.full_like(low, np.nan), where=valid) - 1
            previous = close[first - 1:-1]
            returns = np.divide(close[first:], previous, out=np.full_like(previous, np.nan),
                                where=np.isfinite(previous) & (previous > 0)) - 1
            price = np.where(np.isfinite(close[first:]) & (close[first:] > 0), close[first:], np.nan)
            amplitude = amplitude[first:]
            daily = _cut(amplitude, returns, params.return_fraction)
            self._days[day] = (price, amplitude, daily)
        days = [self._days[day] for day in range(start, end + 1)]
        daily = np.stack([day[2] for day in days])
        # 要求十天日因子均有效，不以短窗口替代缺失天数。
        intraday = (_zscore(daily.mean(axis=0)) + _zscore(daily.std(axis=0))) / 2
        price_cut = np.full(self.axis.tick_count, np.nan)
        for left in range(0, self.axis.tick_count, 128):
            right = min(left + 128, self.axis.tick_count)
            prices = np.concatenate([day[0][:, left:right] for day in days])
            amplitudes = np.concatenate([day[1][:, left:right] for day in days])
            price_cut[left:right] = _cut(amplitudes, prices, params.price_fraction)
        return (_zscore(price_cut) + _zscore(intraday)) / 2


def main(root="Z:/"):
    from GetData import DataPool
    with DataPool(root, asset="stock") as localdata:
        factor = HighFrequencyAmplitude(AmplitudeConfig(), localdata=localdata)
        return run_history(factor, "2010-01-01", "2026-09-30", save=True)


if __name__ == "__main__":
    main()
