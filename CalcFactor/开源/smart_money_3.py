"""聪明钱 3.0 独立因子；逐笔数据口径见 smart_money_l2.md。"""
from dataclasses import dataclass, replace
from pathlib import Path
import sys
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


@dataclass(frozen=True)
class SmartMoneyConfig:
    lookback_days: int = 10
    fraction: float = .2
    secondary_fraction: float = .5
    horizon: int = 5
    variant: str = "baseline"

    def __post_init__(self):
        if self.lookback_days < 1 or self.horizon < 1:
            raise ValueError("窗口必须为正")
        if not 0 < self.fraction <= 1 or not 0 < self.secondary_fraction <= 1:
            raise ValueError("筛选比例必须在 (0,1] 内")
        if self.variant not in ("baseline", "price_impact", "vol_decay", "minute_enhanced",
                                "trade_patient", "order_impact", "tick_spread", "smart_3"):
            raise ValueError("未知因子版本")


def volume_select(key, volume, fraction, *, descending=True):
    """含达到目标累计量的边界整条记录；并列按输入时间顺序。"""
    valid = np.isfinite(key) & np.isfinite(volume) & (volume > 0)
    indices = np.flatnonzero(valid)
    selected = np.zeros(len(volume), dtype=bool)
    if len(indices):
        order = indices[np.argsort(-key[indices] if descending else key[indices], kind="stable")]
        cumulative = np.cumsum(volume[order])
        n = min(len(order), np.searchsorted(cumulative, fraction * cumulative[-1], side="left") + 1)
        selected[order[:n]] = True
    return selected


def q_value(price, volume, selected):
    valid = np.isfinite(price) & (price > 0) & np.isfinite(volume) & (volume > 0)
    selected = valid & selected
    if not selected.any():
        return np.nan
    return ((price[selected] @ volume[selected]) / volume[selected].sum()
            / ((price[valid] @ volume[valid]) / volume[valid].sum()))


def prepare_day(close, volume, horizon):
    """整日全股票并行；前缀和同时计算窗口和及有效样本数。"""
    close, volume = np.asarray(close, float), np.asarray(volume, float)
    price, vol = close[1:], volume[1:]
    valid = np.isfinite(price) & (price > 0) & np.isfinite(vol) & (vol > 0)
    ret = np.divide(price, close[:-1], out=np.full_like(price, np.nan),
                    where=np.isfinite(close[:-1]) & (close[:-1] > 0)) - 1
    score = np.full_like(price, np.nan)
    score[valid] = np.abs(ret[valid]) / vol[valid] ** .25
    impact, decay = np.full_like(price, np.nan), np.full_like(price, np.nan)
    h, n = horizon, len(price)
    if n > 2*h:
        def windows(values, mask):
            sums = np.concatenate((np.zeros_like(values[:1]), np.cumsum(np.where(mask, values, 0.), axis=0)))
            counts = np.concatenate((np.zeros_like(mask[:1], dtype=int), np.cumsum(mask, axis=0)))
            return sums[h:] - sums[:-h], counts[h:] - counts[:-h]
        sums, counts = windows(ret, np.isfinite(ret))
        size = n - 2*h
        good = (counts[:size] == h) & (counts[h+1:] == h)
        impact[h:n-h] = np.where(good, np.abs(sums[h+1:] - sums[:size]), np.nan)
        sums, counts = windows(vol, valid)
        good = (counts[:size] == h) & (counts[h+1:] == h) & (sums[:size] > 0)
        np.divide(sums[h+1:], sums[:size], out=decay[h:n-h], where=good)
    return price, np.where(valid, vol, np.nan), score, impact, decay


def minute_components(days, config):
    """每个交易日为 (close, volume)，含第0格开盘参考价；单只股票。"""
    prepared = [prepare_day(c, v, config.horizon) for c, v in days]
    return window_components(*[np.concatenate(parts) for parts in zip(*prepared)], config)


def window_components(price, volume, score, impact, decay, config, variant=None):
    initial = volume_select(score, volume, config.fraction)
    result = {}
    if variant in (None, "baseline"):
        result["baseline"] = q_value(price, volume, initial)
    for name, key, descending in (("price_impact", impact, True), ("vol_decay", decay, False)):
        if variant not in (None, name, "minute_enhanced", "smart_3"):
            continue
        subset = volume_select(np.where(initial, key, np.nan), volume,
                               config.secondary_fraction, descending=descending)
        result[name] = q_value(price, volume, subset)
    if variant in (None, "minute_enhanced", "smart_3"):
        result["minute_enhanced"] = (result["price_impact"] + result["vol_decay"]) / 2
    return result


def event_q(price, volume, key, config, *, kind, large=None):
    """按股票、十日窗口输入已排序事件；key分别为聪明度、方向差、价差。"""
    price, volume, key = map(lambda x: np.asarray(x, float), (price, volume, key))
    valid = np.isfinite(price) & (price > 0)
    selected = volume_select(np.where(valid, key, np.nan), volume, config.fraction,
                             descending=kind == "order_impact")
    if kind == "trade_patient":
        if large is None:
            raise ValueError("耐心执行因子需要还原委托后的大单参与标记")
        selected &= np.asarray(large, bool)
    elif kind not in ("order_impact", "tick_spread"):
        raise ValueError("未知事件类型")
    return q_value(price, volume, selected)


def block_components(price, volume, score, impact, decay, config, variant):
    """沿时间轴批量稳定排序，复用整体VWAP；列为股票。"""
    valid = np.isfinite(price) & (price > 0) & np.isfinite(volume) & (volume > 0)
    vol = np.where(valid, volume, 0.)
    amount = np.where(valid, price, 0.) * vol

    def select(key, eligible, fraction, descending):
        eligible = eligible & np.isfinite(key)
        order = np.argsort(np.where(eligible, -key if descending else key, np.inf),
                           axis=0, kind="stable")
        sorted_volume = np.take_along_axis(np.where(eligible, vol, 0.), order, axis=0)
        cumulative = np.cumsum(sorted_volume, axis=0)
        target = cumulative[-1] * fraction
        boundary = np.argmax(cumulative >= target, axis=0)
        chosen = (np.arange(len(price))[:, None] <= boundary) & (target > 0)
        mask = np.zeros_like(eligible)
        np.put_along_axis(mask, order, chosen, axis=0)
        return mask & eligible

    total_volume, total_amount = vol.sum(axis=0), amount.sum(axis=0)
    overall = np.divide(total_amount, total_volume, out=np.full(price.shape[1], np.nan),
                        where=total_volume > 0)

    def q(mask):
        selected_volume = np.where(mask, vol, 0.).sum(axis=0)
        selected_amount = np.where(mask, amount, 0.).sum(axis=0)
        selected_price = np.divide(selected_amount, selected_volume,
                                   out=np.full_like(overall, np.nan), where=selected_volume > 0)
        return selected_price / overall

    initial = select(score, valid, config.fraction, True)
    if variant == "baseline":
        return {variant: q(initial)}
    values = {}
    for name, key, descending in (("price_impact", impact, True), ("vol_decay", decay, False)):
        if variant in (name, "minute_enhanced", "smart_3"):
            values[name] = q(select(key, initial, config.secondary_fraction, descending))
    if variant in ("minute_enhanced", "smart_3"):
        values['minute_enhanced'] = (values['price_impact'] + values['vol_decay']) / 2
    return values


from CalcFactor.base.core import FactorBase


class SmartMoney3(FactorBase):
    name = "ky_smart_money_3"
    variant = None

    def __init__(self, params, *, localdata, connection=None, event_provider=None, l2_root=None):
        params = replace(params, variant=self.variant) if self.variant else params
        super().__init__(params, localdata=localdata, connection=connection)
        self.name = "ky_smart_money_" + params.variant
        self.event_provider = event_provider
        if event_provider is None and params.variant in ("trade_patient", "order_impact", "tick_spread", "smart_3"):
            from CalcFactor.开源.smart_money_l2 import L2EventProvider
            self.event_provider = L2EventProvider(localdata, root=l2_root)
        self._days = {}
        self._horizon = None

    def calculate(self, asof, params, external=None):
        if self.variant:
            params = replace(params, variant=self.variant)
        end = self.axis.date_position(asof)
        start = end - params.lookback_days + 1
        result = np.full(self.axis.tick_count, np.nan)
        if start < 0:
            return result
        event_names = ("trade_patient", "order_impact", "tick_spread")
        needed = event_names[:2] if params.variant == "smart_3" else ((params.variant,) if params.variant in event_names else ())
        if needed and self.event_provider is None:
            raise ValueError("逐笔版本需要 event_provider；详见数据契约")
        available = {kind: self.event_provider.available(start, end, kind) for kind in needed} if hasattr(self.event_provider, 'available') else {}
        if needed and available and not any(mask.any() for mask in available.values()):
            return result
        days = []
        if params.variant not in event_names:
            if self._horizon != params.horizon:
                self._days.clear()
                self._horizon = params.horizon
            self._days = {d: value for d, value in self._days.items() if start <= d <= end}
            for day in range(start, end+1):
                if day not in self._days:
                    close, volume = [self.localdata.read(f"m_essentials/{field}", day)
                                     for field in ("close", "volume")]
                    self._days[day] = prepare_day(close, volume, params.horizon)
            days = [self._days[d] for d in range(start, end+1)]
        # 分块拼接一次，避免逐股反复拼接十日数组以及全市场临时排序矩阵。
        minute_values = {}
        for left in range(0, self.axis.tick_count, 128) if days else ():
            right = min(left+128, self.axis.tick_count)
            block = [np.concatenate([day[k][:, left:right] for day in days]) for k in range(5)]
            values = block_components(*block, params, params.variant)
            for offset, stock in enumerate(range(left, right)):
                minute_values[stock] = {key: value[offset] for key, value in values.items()}
        for stock in range(self.axis.tick_count):
            values = minute_values.get(stock, {})
            for kind in needed:
                data = self.event_provider(start, end, stock, kind) if kind not in available or available[kind][stock] else None
                values[kind] = np.nan if data is None else event_q(**data, config=params, kind=kind)
            result[stock] = ((values["minute_enhanced"] + values["trade_patient"] + values["order_impact"]) / 3
                             if params.variant == "smart_3" else values[params.variant])
        return result


class SmartMoneyBaseline(SmartMoney3):
    """基准聪明钱 Q。"""
    variant = "baseline"
    name = "ky_smart_money_baseline"


class SmartPriceImpact(SmartMoney3):
    """聪明价格冲击 Q。"""
    variant = "price_impact"
    name = "ky_smart_money_price_impact"


class SmartVolDecay(SmartMoney3):
    """聪明成交量衰减 Q。"""
    variant = "vol_decay"
    name = "ky_smart_money_vol_decay"


class SmartTradeFlowPatient(SmartMoney3):
    """聪明耐心执行 Q；需要逐笔数据适配。"""
    variant = "trade_patient"
    name = "ky_smart_money_trade_patient"


class SmartOrderFlowImpact(SmartMoney3):
    """聪明委托流冲击 Q；需要逐笔数据适配。"""
    variant = "order_impact"
    name = "ky_smart_money_order_impact"


class SmartTickSpread(SmartMoney3):
    """聪明价差 Q；需要盘口数据适配。"""
    variant = "tick_spread"
    name = "ky_smart_money_tick_spread"


FACTOR_CLASSES = {cls.variant: cls for cls in (
    SmartMoneyBaseline, SmartPriceImpact, SmartVolDecay,
    SmartTradeFlowPatient, SmartOrderFlowImpact, SmartTickSpread)}


def main(root="Z:/", variant=None, event_provider=None,
         start="2010-01-01", end="2026-09-30", save=True, l2_root=None):
    """默认分别计算六个单因子；L2缺失窗口输出NaN。"""
    from GetData import DataPool
    from CalcFactor.base.run import run_history
    with DataPool(root, asset="stock") as localdata:
        variants = (variant,) if variant else tuple(FACTOR_CLASSES)
        if any(key not in FACTOR_CLASSES for key in variants):
            raise ValueError("入口仅输出单因子：" + ", ".join(FACTOR_CLASSES))
        print("本次依次计算并独立保存：" + ", ".join(FACTOR_CLASSES[key].name for key in variants), flush=True)
        results = {}
        for key in variants:
            factor = FACTOR_CLASSES[key](SmartMoneyConfig(), localdata=localdata,
                                         event_provider=event_provider, l2_root=l2_root)
            print(f"开始：{factor.name}，区间 {start} 至 {end}", flush=True)
            results[key] = run_history(factor, start, end, save=save)
        return results[variant] if variant else results


if __name__ == "__main__":
    main()
