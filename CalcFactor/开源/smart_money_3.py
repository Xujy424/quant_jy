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


def prepare_day(close, volume, horizon, enhanced=True):
    """整日全股票并行；前缀和同时计算窗口和及有效样本数。"""
    close, volume = np.asarray(close, float), np.asarray(volume, float)
    price, vol = close[1:], volume[1:]
    valid = np.isfinite(price) & (price > 0) & np.isfinite(vol) & (vol > 0)
    ret = np.divide(price, close[:-1], out=np.full_like(price, np.nan),
                    where=np.isfinite(close[:-1]) & (close[:-1] > 0)) - 1
    score = np.full_like(price, np.nan)
    score[valid] = np.abs(ret[valid]) / vol[valid] ** .25
    if not enhanced:
        return price, np.where(valid, vol, np.nan), score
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
    """Single-stock compatibility wrapper around the shared numerical kernel."""
    variants = ('baseline','price_impact','vol_decay','minute_enhanced') if variant is None else variant
    arrays = [np.asarray(x)[:,None] if x is not None else None
              for x in (price,volume,score,impact,decay)]
    return {key:values[0] for key,values in block_components(*arrays,config,variants).items()}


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
    """Contiguous stock/time rows: one primary sort, shared VWAP denominator."""
    requested = set(variant) if isinstance(variant, tuple) else {variant}
    price, volume, score = [np.ascontiguousarray(x.T) for x in (price, volume, score)]
    valid = np.isfinite(price) & (price > 0) & np.isfinite(volume) & (volume > 0)
    volume = np.where(valid, volume, 0.)
    amount = np.where(valid, price, 0.) * volume
    total_volume, total_amount = volume.sum(axis=1), amount.sum(axis=1)
    rank = np.arange(price.shape[1])[None, :]

    def select(key, eligible, fraction, descending, need_mask=False, need_q=True):
        eligible = eligible & np.isfinite(key)
        order = np.argsort(np.where(eligible, -key if descending else key, np.inf),
                           axis=1, kind='stable')
        sorted_volume = np.take_along_axis(np.where(eligible, volume, 0.), order, axis=1)
        cumulative = np.cumsum(sorted_volume, axis=1)
        target = cumulative[:, -1] * fraction
        boundary = np.argmax(cumulative >= target[:, None], axis=1)
        chosen = (rank <= boundary[:, None]) & (target[:, None] > 0)
        q = None
        if need_q:
            selected_volume = np.where(chosen, sorted_volume, 0.).sum(axis=1)
            sorted_amount = np.take_along_axis(np.where(eligible, amount, 0.), order, axis=1)
            selected_amount = np.where(chosen, sorted_amount, 0.).sum(axis=1)
            denominator = selected_volume * total_amount
            q = np.divide(selected_amount * total_volume, denominator,
                          out=np.full(len(price), np.nan), where=denominator > 0)
        mask = None
        if need_mask:
            mask = np.zeros_like(eligible)
            np.put_along_axis(mask, order, chosen, axis=1)
            mask &= eligible
        return q, mask

    enhanced = bool(requested - {'baseline'})
    baseline, initial = select(score, valid, config.fraction, True, enhanced, 'baseline' in requested)
    result = {'baseline': baseline} if 'baseline' in requested else {}
    for name, key, descending in (('price_impact', impact, True), ('vol_decay', decay, False)):
        if requested.intersection((name, 'minute_enhanced', 'smart_3')):
            result[name], _ = select(np.ascontiguousarray(key.T), initial,
                                     config.secondary_fraction, descending)
    if requested.intersection(('minute_enhanced', 'smart_3')):
        result['minute_enhanced'] = (result['price_impact'] + result['vol_decay']) / 2
    return result


from CalcFactor.base.core import FactorBase


class SmartMoney3(FactorBase):
    name = "ky_smart_money_3"
    variant = None

    def __init__(self, params, *, localdata, connection=None, event_provider=None, l2_root=None):
        params = replace(params, variant=self.variant) if self.variant else params
        super().__init__(params, localdata=localdata, connection=connection)
        self.name = "ky_smart_money_" + params.variant
        self._calculator = SharedCalculator(localdata,event_provider=event_provider,l2_root=l2_root)

    def calculate(self, asof, params, external=None):
        if self.variant:
            params = replace(params, variant=self.variant)
        return self._calculator.calculate(asof, params, (params.variant,))[params.variant]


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


class SharedCalculator:
    """日期为外层；分钟股票块并行，L2批次共享只读事件缓存。"""
    def __init__(self, localdata, *, event_provider=None, l2_root=None, workers=2):
        if workers < 1:
            raise ValueError('workers必须为正')
        self.localdata, self.axis = localdata, localdata.axis
        self.provider = event_provider
        self.l2_root, self.workers = l2_root, workers
        self.days, self.mode = {}, None
        self.executor = None

    def calculate(self, asof, config, variants):
        from concurrent.futures import ThreadPoolExecutor
        from contextlib import nullcontext
        variants = tuple(variants)
        end = self.axis.date_position(asof)
        start = end-config.lookback_days+1
        output = {key: np.full(self.axis.tick_count, np.nan) for key in variants}
        if start < 0:
            return output
        wanted = set(variants)
        if 'smart_3' in wanted:
            wanted.update(('minute_enhanced', 'trade_patient', 'order_impact'))
        minute = wanted.intersection(('baseline', 'price_impact', 'vol_decay', 'minute_enhanced'))
        if minute:
            enhanced = minute != {'baseline'}
            mode = (config.horizon, enhanced)
            if mode != self.mode:
                self.days.clear()
                self.mode = mode
            self.days = {d:x for d,x in self.days.items() if start <= d <= end}
            for d in range(start,end+1):
                if d not in self.days:
                    self.days[d] = prepare_day(*[self.localdata.read('m_essentials/'+field,d)
                                                for field in ('close','volume')],config.horizon,enhanced)
            days = [self.days[d] for d in range(start,end+1)]
            def compute(left):
                right = min(left+128,self.axis.tick_count)
                block = [np.concatenate([d[k][:,left:right] for d in days]) for k in range(len(days[0]))]
                if not enhanced:
                    block.extend((None,None))
                return left,right,block_components(*block,config,'baseline' if not enhanced else tuple(minute))
            for key in minute:
                if key not in output:
                    output[key] = np.full(self.axis.tick_count,np.nan)
            context = nullcontext(self.executor) if self.executor is not None or self.workers == 1 else ThreadPoolExecutor(max_workers=self.workers)
            with context as executor:
                blocks = range(0,self.axis.tick_count,128)
                computed = map(compute,blocks) if executor is None else executor.map(compute,blocks)
                for left,right,values in computed:
                    for key in minute:
                        output[key][left:right] = values[key]
        event = tuple(key for key in ('trade_patient','order_impact','tick_spread') if key in wanted)
        if event:
            if self.provider is None:
                from CalcFactor.开源.smart_money_l2 import L2EventProvider
                self.provider = L2EventProvider(self.localdata,root=self.l2_root)
            ready = {key:self.provider.available(start,end,key) for key in event} if hasattr(self.provider,'available') else {}
            for key in event:
                if key not in output:
                    output[key] = np.full(self.axis.tick_count,np.nan)
            for stock in range(self.axis.tick_count):
                for key in event:
                    if key in ready and not ready[key][stock]:
                        continue
                    data = self.provider(start,end,stock,key)
                    if data is not None:
                        output[key][stock] = event_q(**data,config=config,kind=key)
        if 'smart_3' in variants:
            output['smart_3'] = (output['minute_enhanced']+output['trade_patient']+output['order_impact'])/3
        return {key:output[key] for key in variants}


def main(root="Z:/", variant=None, event_provider=None,
         start="2010-01-01", end="2026-09-30", save=True, l2_root=None, workers=2):
    """默认分别计算六个单因子；L2缺失窗口输出NaN。"""
    from GetData import DataPool
    from contextlib import ExitStack
    from tqdm.auto import tqdm
    from CalcFactor.base.core import factor_matrix
    with DataPool(root, asset="stock") as localdata:
        variants = (variant,) if variant else tuple(FACTOR_CLASSES)
        if any(key not in FACTOR_CLASSES for key in variants):
            raise ValueError("入口仅输出单因子：" + ", ".join(FACTOR_CLASSES))
        print("本次按日共享计算并独立保存：" + ", ".join(FACTOR_CLASSES[key].name for key in variants), flush=True)
        begin,finish = np.datetime64(start,'D'),np.datetime64(end,'D')
        if np.isnat(begin) or np.isnat(finish) or begin > finish:
            raise ValueError('日期范围无效')
        left,right = np.searchsorted(localdata.axis.trade_dates,begin),np.searchsorted(localdata.axis.trade_dates,finish,side='right')
        dates = localdata.axis.trade_dates[left:right]
        if not len(dates):
            raise ValueError('区间没有交易日')
        calculator = SharedCalculator(localdata,event_provider=event_provider,l2_root=l2_root,workers=workers)
        results = {}
        with ExitStack() as stack:
            if workers > 1:
                from concurrent.futures import ThreadPoolExecutor
                calculator.executor = stack.enter_context(ThreadPoolExecutor(max_workers=workers))
            stores = {}
            for key in variants:
                path = Path(root)/localdata.asset/'factor_pool'/(FACTOR_CLASSES[key].name+'.bin') if save else None
                stores[key] = stack.enter_context(factor_matrix(path,localdata.axis)) if save else np.empty((len(dates),localdata.axis.tick_count),dtype='float32')
                results[key] = (dates,None if save else stores[key],path)
            for i,date in enumerate(tqdm(dates,desc='smart_money_shared',unit='day')):
                values = calculator.calculate(date,SmartMoneyConfig(),variants)
                for key in variants:
                    stores[key][left+i if save else i,:localdata.axis.tick_count] = values[key]
        return results[variant] if variant else results


if __name__ == "__main__":
    main(root='/data/shanghai/xujiayi/workflow/data')
