"""按目标权重生成订单并模拟日频成交、成本和组合收益。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PortfolioResult:
    """回测结果，所有表均按日期和股票对齐。"""
    daily: pd.DataFrame
    target: pd.DataFrame
    shares: pd.DataFrame
    trades: pd.DataFrame
    diagnostics: pd.DataFrame


def simulate_theoretical(base, frame, capital=1e8, rebalance_days=1, *, rebalance=None):
    """Unconstrained, no-cost target portfolio using accurate daily pct returns."""
    dates, stocks = frame.index, frame.columns
    target = frame.fillna(0).to_numpy(float)
    if rebalance is None:
        rebalance = (np.arange(len(dates)) > 0) & ((np.arange(len(dates)) - 1) % rebalance_days == 0)
    else:
        rebalance = np.asarray(rebalance, dtype=bool)
    for t in range(1, len(dates)):
        if not rebalance[t]:
            target[t] = target[t - 1]
    returns = base.pct.reindex(index=dates, columns=stocks).to_numpy(float)
    pnl = np.zeros(len(dates)); nav = np.ones(len(dates))
    weights = target[0].copy()
    for t in range(1, len(dates)):
        pnl[t] = capital * nav[t - 1] * np.dot(weights, np.nan_to_num(returns[t], nan=0.0))
        nav[t] = nav[t - 1] + pnl[t] / capital
        weights = weights * (1 + np.nan_to_num(returns[t], nan=0.0)) * nav[t - 1] / nav[t]
        if rebalance[t]:
            weights = target[t].copy()
    daily = pd.DataFrame({"equity": capital * nav, "nav": nav, "fill_ratio": 1.0, "cash": 0.0, "gross_pnl": pnl,
                          "net_pnl": pnl, "trade_fee": 0.0, "commission": 0.0,
                          "stamp_tax": 0.0, "impact": 0.0, "borrow": 0.0,
                          "turnover": 0.0, "rebalance": rebalance}, index=dates)
    return PortfolioResult(daily, pd.DataFrame(target, index=dates, columns=stocks),
                           pd.DataFrame(index=dates), pd.DataFrame(index=dates),
                           pd.DataFrame(index=dates))


def calc_cost(change, price, amount, commission, stamp_tax, impact_coefficient):
    value = change * price
    traded = np.abs(value)
    participation = np.divide(
        traded, amount, out=np.zeros_like(traded), where=amount > 0
    )
    return (
        traded.sum() * commission,
        -np.minimum(value, 0.).sum() * stamp_tax,
        np.sum(traded * impact_coefficient / 100 * np.sqrt(participation)),
    )


def simulate(
        base, frame, commission=.003, stamp_tax=.0005,
        execution_price="vwap", capital=1e8, max_participation=.1,
        impact_coefficient=.001, lot_size=100, borrow_rate=0.,
        rebalance_days=1):
    """T 日信号于 T+1 日执行；按执行价估值，收益使用 base.pct。"""
    dates, stocks = frame.index, frame.columns
    target = frame.fillna(0).to_numpy(dtype=float, copy=True)
    rebalance = (np.arange(len(dates)) > 0) & ((np.arange(len(dates)) - 1) % rebalance_days == 0)
    for t in range(1, len(dates)):
        if not rebalance[t]:
            target[t] = target[t - 1]

    names = (execution_price, "st", "amount", "tradable_t", "adjustment", "close")
    data = {
        name: base.fields[name].reindex(index=dates, columns=stocks).to_numpy()
        for name in names
    }
    prices = data[execution_price].astype(float)
    returns = base.pct.reindex(index=dates, columns=stocks).to_numpy(float)
    n_stocks = target.shape[1]
    holdings = np.zeros_like(target)
    trades = np.zeros_like(target)
    value = float(capital)
    cash = value
    shares = np.zeros(n_stocks)
    rows, diagnostics = [], []
    last_price = np.zeros(n_stocks)
    last_adjustment = np.full(n_stocks, np.nan)

    for t, date in enumerate(dates):
        adjustment = data["adjustment"][t].astype(float)
        valid_adjustment = np.isfinite(adjustment) & (adjustment > 0)
        if np.any((shares != 0) & ~valid_adjustment):
            raise ValueError(f"{date} 持仓缺少有效的精确复权因子")
        ratio = np.divide(adjustment, last_adjustment,
                          out=np.ones(n_stocks),
                          where=valid_adjustment & np.isfinite(last_adjustment))
        previous_position = shares * last_price
        shares *= ratio
        last_price /= ratio
        trade_price = np.where(
            np.isfinite(prices[t]) & (prices[t] > 0), prices[t], 0.
        )
        amount = np.nan_to_num(data["amount"][t].astype(float), nan=0., posinf=0., neginf=0.).clip(0.)

        close = data["close"][t].astype(float)
        mark_price = np.where(np.isfinite(close) & (close > 0), close, last_price)
        if t:
            # Reconcile corporate actions to total returns, including cash dividends.
            expected = previous_position * (1 + np.nan_to_num(returns[t], nan=0.0))
            cash += (expected - shares * mark_price).sum()
        # 按成交价计算调仓前资产及目标股数。
        pretrade_value = cash + shares @ np.where(trade_price > 0, trade_price, mark_price)
        desired = np.divide(
            target[t] * (capital if t == 0 else pretrade_value), trade_price,
            out=np.zeros(n_stocks), where=trade_price > 0,
        )
        desired = np.trunc(desired / lot_size) * lot_size
        desired[data["st"][t] == 1] = 0.
        
        requested = desired - shares
        if t > 0 and not rebalance[t]:
            requested[:] = 0.
        max_shares = np.divide(
            amount * max_participation, trade_price,
            out=np.zeros(n_stocks), where=trade_price > 0,
        )
        order = np.trunc(
            np.sign(requested) * np.minimum(np.abs(requested), max_shares)
            / lot_size
        ) * lot_size
        tradable = (trade_price > 0) & valid_adjustment & (data["tradable_t"][t] == 1)
        order[~tradable] = 0.

        # 完全退出且成交量允许时，卖出复权产生的零股。
        exiting = (desired == 0) & (np.abs(requested) <= max_shares) & tradable
        order[exiting] = requested[exiting]
        if t == 0:
            # 首日按收盘价建立初始仓位，不计交易费用及成交量限制。
            invalid = (target[t] != 0) & ((trade_price <= 0) | ~valid_adjustment)
            desired[invalid] = 0.
            order = desired - shares
            trade_price = mark_price.copy()
            desired = np.trunc(np.divide(target[t] * capital, trade_price, out=np.zeros(n_stocks), where=trade_price > 0) / lot_size) * lot_size
            desired[invalid] = 0.
            order = desired - shares
        day_commission = commission if t else 0.
        day_tax = stamp_tax if t else 0.
        day_impact = impact_coefficient if t else 0.
        sell, buy = np.minimum(order, 0.), np.maximum(order, 0.)
        sell_commission, sell_tax, sell_impact = calc_cost(
            sell, trade_price, amount, day_commission, day_tax, day_impact
        )
        cash += -sell @ trade_price 
        sell_cost = sell_commission + sell_tax + sell_impact

        def buy_requirement(candidate):
            fee = calc_cost(
                candidate, trade_price, amount,
                day_commission, day_tax, day_impact,
            )
            return candidate @ trade_price + sum(fee)

        if buy_requirement(buy) > cash-sell_cost:
            low, high = 0., 1.
            for _ in range(50):
                scale = (low + high) / 2
                candidate = np.floor(buy * scale / lot_size) * lot_size
                if buy_requirement(candidate) <= cash-sell_cost:
                    low = scale
                else:
                    high = scale
            buy = np.floor(buy * low / lot_size) * lot_size

        order = sell + buy
        cash -= buy @ trade_price
        buy_commission, buy_tax, buy_impact = calc_cost(
            buy, trade_price, amount, day_commission, day_tax, day_impact
        )
        buy_cost = buy_commission + buy_tax + buy_impact

        shares += order

        position_value = shares @ mark_price
        borrow_cost = (np.maximum(-shares, 0.) * mark_price).sum() * borrow_rate / 252 if t else 0.
        total_cost = buy_cost + sell_cost + borrow_cost 

        current_gross_value = cash + position_value  # 扣费前资产价值
        gross_pnl = current_gross_value - value     # 扣费前pnl
        net_pnl = gross_pnl - total_cost      # 扣费后pnl
        current_value = current_gross_value - total_cost    # 扣费后资产价值
        cash -= total_cost
        
        if not np.isfinite(current_value) or current_value <= 0:
            raise ValueError(f"{date} 组合净资产非正，回测终止")

        holdings[t], trades[t] = shares, order
        requested_value = np.abs(requested * trade_price).sum()
        traded_value = np.abs(order * trade_price).sum()
        fill_ratio = np.clip(traded_value / requested_value, 0, 1) if requested_value > 0 else 0.

        rows.append({
            "equity": current_value,
            "position_value": position_value,
            "nav": current_value / capital,
            "cash": cash,
            "gross_pnl": gross_pnl,
            "net_pnl": net_pnl,
            "fill_ratio": fill_ratio if t!=0 else 0,
            "turnover": (traded_value if t!=0 else 0) / value / 2,
            'trade_fee': total_cost if t!=0 else 0, 
            "commission": (sell_commission+buy_commission) if t!=0 else 0,
            "stamp_tax": (sell_tax+buy_tax) if t!=0 else 0,
            "impact": (sell_impact+buy_impact) if t!=0 else 0,
            "borrow": borrow_cost if t!=0 else 0,
            "requested_value": requested_value,
            "traded_value": traded_value,
            "rebalance": bool(rebalance[t]),
        })
        diagnostics.append({
            "target_gap": np.abs(order - requested).sum(),
            "initial_unpriced_weight": float(np.abs(target[t][invalid]).sum()) if t == 0 else 0.,
            "gross_exposure": np.abs(shares * mark_price).sum() / current_value,
            "net_exposure": position_value / current_value,
        })
        value = current_value
        last_price = mark_price.copy()
        last_adjustment = np.where(valid_adjustment, adjustment, last_adjustment)

    return PortfolioResult(
        pd.DataFrame(rows, index=dates),
        pd.DataFrame(target, index=dates, columns=stocks),
        pd.DataFrame(holdings, index=dates, columns=stocks),
        pd.DataFrame(trades, index=dates, columns=stocks),
        pd.DataFrame(diagnostics, index=dates),
    )
