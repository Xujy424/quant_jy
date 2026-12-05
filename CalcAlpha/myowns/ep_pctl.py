"""行业相对EP历史偏离分位数因子。

EP_REL_PCTL:
    正EP长期线性回归 + 历史残差分位数。

LOG_EP_REL_PCTL:
    正EP长期对数回归 + 历史残差分位数。

所有回归拟合及历史残差分布均不包含当日。
"""

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(
        0, str(Path(__file__).resolve().parents[1])
    )

from CalcAlpha.base.core import FactorBase
from CalcAlpha.base.run import run_history


@dataclass(frozen=True)
class EPRelPCTLConfig:
    years: int = 3
    min_observations: int = 504
    pe_field: str = "fundamental/valuation/pe_ttm"
    industry_field: str = "industry/industry"
    denominator_tolerance: float = 1e-12
    def __post_init__(self):
        if self.years < 1:
            raise ValueError("years 必须为正")

        if self.min_observations < 5:
            raise ValueError("min_observations 至少为 5")

        if self.denominator_tolerance <= 0:
            raise ValueError("denominator_tolerance 必须为正")


class EPRelPCTLBase(FactorBase):
    """行业相对EP历史偏离分位数公共基类。"""
    dependencies = (
        "fundamental/valuation/pe_ttm",
        "industry/industry",
    )
    log_transform = False
    def __init__(self, params, *, localdata, connection=None):
        super().__init__(
            params,
            localdata=localdata,
            connection=connection,
        )

        self._cache_params = None
        self._rows = {}
    def _ep_row(self, day, cfg):
        """计算并缓存单日正EP及行业正EP中位数。"""

        if day not in self._rows:

            n = self.localdata.axis.tick_count

            pe = np.asarray(
                self.localdata.read(cfg.pe_field, day),
                dtype=float,
            )[:n]

            industry = np.asarray(
                self.localdata.read(cfg.industry_field, day),
                dtype=float,
            )[:n]

            # 仅保留正PE
            ep = np.divide(
                1.0,
                pe,
                out=np.full_like(pe, np.nan),
                where=np.isfinite(pe) & (pe > 0),
            )

            # 计算行业内正EP中位数
            ind_ep = np.full_like(ep, np.nan)

            codes = np.unique(
                industry[np.isfinite(industry)]
            )

            for code in codes:

                members = industry == code

                valid = members & np.isfinite(ep)

                if valid.any():
                    ind_ep[members] = np.median(ep[valid])

            # LOG版本在行业EP中位数计算完成后取对数
            if self.log_transform:
                with np.errstate(
                    divide="ignore", invalid="ignore"
                ):
                    ep = np.log(ep)
                    ind_ep = np.log(ind_ep)

            self._rows[day] = (ep, ind_ep)

        return self._rows[day]
    def _get_window(self, asof, cfg):
        """确定滚动窗口，包含当日用于信号计算。"""

        axis = self.axis

        end = axis.date_position(asof)

        dates = np.asarray(
            axis.trade_dates,
            dtype="datetime64[D]",
        )

        cutoff = (
            pd.Timestamp(dates[end])
            - pd.DateOffset(years=cfg.years)
        )

        start = int(
            np.searchsorted(
                dates,
                cutoff.to_datetime64(),
            )
        )

        # 数据起始时间不足完整三年时，不计算
        if cutoff < pd.Timestamp(dates[0]):
            return None

        if end - start < cfg.min_observations:
            return None

        return start, end
    def _get_history(self, start, end, cfg):
        """读取滚动窗口数据，并清理过期缓存。"""

        rows = [
            self._ep_row(day, cfg)
            for day in range(start, end + 1)
        ]

        # 矩阵形状：(股票数, 时间长度)
        ep = np.stack(
            [row[0] for row in rows],
            axis=1,
        )

        ind_ep = np.stack(
            [row[1] for row in rows],
            axis=1,
        )

        # 仅保留当前滚动窗口缓存
        for day in list(self._rows):
            if day < start or day > end:
                del self._rows[day]

        return ep, ind_ep
    @staticmethod
    def _residual_percentile(y, z, cfg):
        """向量化计算长期回归残差的历史分位数。

        Parameters
        ----------
        y : ndarray
            个股EP或Log EP，最后一列为当日。

        z : ndarray
            行业EP或Log EP，最后一列为当日。

        Returns
        -------
        ndarray
            每只股票的历史残差分位数因子。
        """

        n_stocks = y.shape[0]

        out = np.full(n_stocks, np.nan)

        # 历史拟合区间，不包含当日
        yh = y[:, :-1]
        zh = z[:, :-1]

        valid = (
            np.isfinite(yh)
            & np.isfinite(zh)
        )

        nobs = valid.sum(axis=1)

        # 当日必须具有有效的个股EP及行业EP
        eligible = (
            (nobs >= cfg.min_observations)
            & np.isfinite(y[:, -1])
            & np.isfinite(z[:, -1])
        )

        idx = np.flatnonzero(eligible)

        if len(idx) == 0:
            return out

        yh = yh[idx]
        zh = zh[idx]

        mask = valid[idx]
        n = nobs[idx]

        # -------------------------------
        # 1. 向量化OLS长期均衡关系
        # y = alpha + beta * z + residual
        # -------------------------------

        x = np.where(mask, zh, 0.0)
        target = np.where(mask, yh, 0.0)

        x_mean = x.sum(axis=1) / n
        y_mean = target.sum(axis=1) / n

        xc = np.where(
            mask,
            x - x_mean[:, None],
            0.0,
        )

        yc = np.where(
            mask,
            target - y_mean[:, None],
            0.0,
        )

        sxx = np.sum(xc * xc, axis=1)
        sxy = np.sum(xc * yc, axis=1)

        good = (
            np.isfinite(sxx)
            & np.isfinite(sxy)
            & (sxx > cfg.denominator_tolerance)
        )

        if not good.any():
            return out

        idx = idx[good]

        yh = yh[good]
        zh = zh[good]

        mask = mask[good]
        n = n[good]

        beta = sxy[good] / sxx[good]

        alpha = (
            y_mean[good]
            - beta * x_mean[good]
        )

        # -------------------------------
        # 2. 计算历史长期均衡残差
        # -------------------------------

        historical_estimate = (
            alpha[:, None]
            + beta[:, None] * zh
        )

        historical_residual = np.where(
            mask,
            yh - historical_estimate,
            np.nan,
        )

        # -------------------------------
        # 3. 计算当日长期均衡残差
        # -------------------------------

        current_estimate = (
            alpha
            + beta * z[idx, -1]
        )

        current_residual = (
            y[idx, -1]
            - current_estimate
        )

        # -------------------------------
        # 4. 计算历史经验CDF
        # P = count(u_hist <= u_today) / N
        # -------------------------------

        count = np.sum(
            mask & (
                historical_residual
                <= current_residual[:, None]
            ),
            axis=1,
        )

        percentile = count / n

        # 将 [0, 1] 映射到 [-1, 1]
        value = 2.0 * percentile - 1.0

        finite = np.isfinite(value)

        out[idx[finite]] = value[finite]

        return out
    def calculate(self, asof, params, external=None):
        """计算指定交易日的因子值。"""

        cfg = params

        if cfg != self._cache_params:
            self._rows.clear()
            self._cache_params = cfg

        out = np.full(
            self.axis.tick_count,
            np.nan,
            dtype=np.float32,
        )

        window = self._get_window(asof, cfg)

        if window is None:
            return out

        start, end = window

        ep, ind_ep = self._get_history(
            start,
            end,
            cfg,
        )

        result = self._residual_percentile(
            ep,
            ind_ep,
            cfg,
        )

        return result.astype(np.float32)


class EPRelPCTLFactor(EPRelPCTLBase):
    """正EP线性长期均衡残差分位数。"""
    name = "ep_rel_pctl"
    log_transform = False


class LogEPRelPCTLFactor(EPRelPCTLBase):
    """正EP对数长期均衡残差分位数。"""
    name = "log_ep_rel_pctl"
    log_transform = True


def main(root="Z:/", start="2010-01-01", end="2026-09-30", *, save=True):
    """分别计算并保存两个因子的历史结果。"""
    from GetData import DataPool
    ROOT = Path(root)
    PARAMS = EPRelPCTLConfig(
        years=3,
        min_observations=504,
    )
    with DataPool(ROOT, asset="stock") as localdata:

        results = {}

        for factor_cls in (
            EPRelPCTLFactor,
            LogEPRelPCTLFactor,
        ):

            factor = factor_cls(
                PARAMS,
                localdata=localdata,
            )

            results[factor.name] = run_history(
                factor,
                start, end, save=save,
            )

        return results


if __name__ == "__main__":
    import os
    _LINUX_ROOT = Path(
        "/data/shanghai/xujiayi/workflow/data"
    )
    _WINDOWS_ROOT = Path("Z:/")
    ROOT = Path(
        os.environ.get(
            "RESEARCH_DATA_ROOT",
            _WINDOWS_ROOT
            if os.name == "nt"
            else _LINUX_ROOT,
        )
    )
    main(ROOT)