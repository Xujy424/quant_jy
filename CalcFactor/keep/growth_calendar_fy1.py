"""成长日历 FY1 预期利润水位增强版。

作者：xjy
创建日期：2026-12-30

构造逻辑：
1. 沿用 growth_calendar 的三项单季成长、财报累计归母净利润增速。
2. 全年使用朝阳永续滚动 FY1 全年归母净利润预测替换 TTM 利润水位。
   1—4 月 FY1 为上一自然年，5—12 月为当年；本地预测矩阵始终取第1层
   （从0计数），预测利润由万元转为元。
3. 历史参照对齐 FY1 目标财年，取此前三个正式年度利润的可得均值，至少
   两年有效；水位=(预测利润-历史均值)/(两者绝对值之和)。不补未来年报。
4. 重新合成低基数得分，重新剥离成长的基数暴露，再构建 N/H/L 状态。
   固定持有月：1、6、12月为H，2、9、11月为L，其余N；也支持原滚动日历。
5. 财报公告次日起可用，月末生成信号；滚动选月收益用日涨跌幅复合，避免
   复权价格异常。缺失预测或历史不足时输出缺失，不回退到原财报水位。

调用接口与原脚本一致，输出使用 growth_fy1_ 前缀，不覆盖原成长日历。
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from CalcFactor.base.run import run_history
from CalcFactor.keep.growth_calendar import (
    GrowthCalendarFactor, GrowthCalendarParams, compose_states, divide,
)


def fy1_profit_level(formal, first_period, prediction, asof):
    """使用信号时点已可得的正式年度利润，计算财年对齐的 FY1 水位。"""
    day = pd.Timestamp(asof)
    year = day.year if day.month >= 5 else day.year - 1
    annual = np.full((3, len(prediction)), np.nan)
    for i, offset in enumerate((1, 2, 3)):
        row = (year - offset) * 4 + 3 - first_period
        if 0 <= row < len(formal):
            annual[i] = formal[row]
    count = np.isfinite(annual).sum(axis=0)
    mean = divide(np.nansum(annual, axis=0), count)
    level = divide(prediction - mean, np.abs(prediction) + np.abs(mean))
    level[count < 2] = np.nan
    return level


class GrowthCalendarFY1Factor(GrowthCalendarFactor):
    dependencies = GrowthCalendarFactor.dependencies + (
        'zyyx/con_forecast/con_np', 'd_essentials/pct',
    )

    def __init__(self, params, *, localdata, connection):
        allowed = {'Growth', 'LowBase', 'Growth_N', 'Growth_L', 'Growth_H',
                   'Growth_Cal_LN', 'Growth_Cal_LHN', 'Growth_Cal_Roll'}
        if params.variant not in allowed:
            raise ValueError(f'unsupported variant: {params.variant}')
        super().__init__(params, localdata=localdata, connection=connection)
        self.name = 'growth_fy1_' + params.variant.removeprefix('Growth_').lower()

    def states(self, day, params):
        day = pd.Timestamp(day)
        key = (day, params.tilt)
        if key not in self._states:
            history = self.fetch(day, params)
            row = self.axis.date_position(day)
            read = lambda field: np.asarray(self.localdata.read(field, row), float)
            cap, industry = read('d_essentials/total_mv'), read('industry/industry')
            eligible = read('basic/tradable_t') == 1
            eligible &= self.listed.le(day - pd.DateOffset(years=1)).to_numpy()
            raw = history.read(day)
            # 更新器在5月滚动第0层基年，FY1因此全年固定为第1层。
            prediction = read('zyyx/con_forecast/con_np')[1] * 10000
            raw[:, 4] = fy1_profit_level(
                history.values[2, 1, 0], history.first, prediction, day,
            )
            raw[~eligible] = np.nan
            self._states[key] = compose_states(raw, cap, industry, params.tilt)
        return self._states[key]

    def monthly_returns(self, year, params):
        """仅用此前完整年份、同月的 N/H/L 多头毛收益学习日历。"""
        ends = self.month_ends
        selected = np.flatnonzero(
            (ends.year >= year - params.lookback_years) & (ends.year < year))
        records, months = [], []
        for i in selected[selected > 0]:
            previous, current = ends[i - 1], ends[i]
            states = self.states(previous, params)
            start = self.axis.date_position(previous) + 1
            stop = self.axis.date_position(current)
            daily = np.asarray(self.localdata.read(
                'd_essentials/pct', stop, start), float) / 100
            returns = np.prod(1 + np.where(np.isfinite(daily), daily, 0), axis=0) - 1
            invalid = ~np.isfinite(daily).any(axis=0) | np.any(daily < -1, axis=0)
            returns[invalid] = np.nan
            ids = np.flatnonzero(np.isfinite(states['Growth_N']))
            count = max(1, int(np.ceil(len(ids) * .1)))
            record = {}
            for state in 'NHL':
                chosen = ids[np.argsort(-states[f'Growth_{state}'][ids],
                                       kind='stable')[:count]]
                # 与原选月一致：不按未来收益是否可得筛选股票。
                record[state] = returns[chosen].mean() if len(chosen) else np.nan
            records.append(record)
            months.append(current)
        return pd.DataFrame(records, index=pd.DatetimeIndex(months), columns=list('NHL'))


def main(root=None, start='2013-01-01', end=None, *,
         params=GrowthCalendarParams(), save=True):
    from GetData import DataPool
    from UpdateData.config import ROOT, get_jy_conn

    connection = get_jy_conn()
    try:
        with DataPool(ROOT if root is None else root, asset='stock') as pool:
            factor = GrowthCalendarFY1Factor(params, localdata=pool, connection=connection)
            return run_history(factor, start,
                               pool.axis.trade_dates[-1] if end is None else end, save=save)
    finally:
        connection.close()
        get_jy_conn.cache_clear()


if __name__ == '__main__':
    main(params=GrowthCalendarParams(variant='Growth_Cal_LHN'))
