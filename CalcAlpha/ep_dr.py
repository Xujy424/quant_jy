"""行业相对盈利收益率：三年滚动 ECM，拟合区间不包含当日。"""
from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from CalcAlpha.base.core import FactorBase
from CalcAlpha.base.run import run_history


@dataclass(frozen=True)
class EPDRConfig:
    exclude_negative_ep: bool = False
    years: int = 3
    min_observations: int = 504
    pe_field: str = "fundamental/valuation/pe_ttm"
    industry_field: str = "industry/industry"
    denominator_tolerance: float = 1e-10

    def __post_init__(self):
        if self.years < 1 or self.min_observations < 5:
            raise ValueError("years 必须为正，min_observations 至少为 5")
        if self.denominator_tolerance <= 0:
            raise ValueError("denominator_tolerance 必须为正")


class EPDRFactor(FactorBase):
    name = "ep_dr"
    dependencies = ("fundamental/valuation/pe_ttm", "industry/industry")

    def __init__(self, params, *, localdata, connection=None):
        super().__init__(params, localdata=localdata, connection=connection)
        self._cache_params = None
        self._rows = {}

    def _ep_row(self, day, cfg):
        """缓存历史当日 EP 和行业中位数，复用重叠窗口。"""
        if day not in self._rows:
            n = self.localdata.axis.tick_count
            pe = np.asarray(self.localdata.read(cfg.pe_field, day), float)[:n]
            industry = np.asarray(
                self.localdata.read(cfg.industry_field, day), float
            )[:n]

            ep = np.divide(
                1., pe,
                out=np.full_like(pe, np.nan),
                where=np.isfinite(pe) & (
                    (pe > 0) if cfg.exclude_negative_ep else (pe != 0)
                )
            )

            ind = np.full_like(ep, np.nan)
            for code in np.unique(industry[np.isfinite(industry)]):
                members = industry == code
                valid = members & np.isfinite(ep)
                if valid.any():
                    ind[members] = np.median(ep[valid])

            self._rows[day] = (ep, ind)

        return self._rows[day]

    def calculate(self, asof, params, external=None):
        axis, cfg = self.axis, params

        if cfg != self._cache_params:
            self._rows.clear()
            self._cache_params = cfg

        end = axis.date_position(asof)
        dates = np.asarray(axis.trade_dates, dtype="datetime64[D]")
        cutoff = pd.Timestamp(dates[end]) - pd.DateOffset(years=cfg.years)
        start = int(np.searchsorted(dates, cutoff.to_datetime64()))

        out = np.full(axis.tick_count, np.nan, dtype=np.float32)

        # 要求完整日历窗口，并额外保留一行用于滞后项。
        if start < 1 or end - start < cfg.min_observations:
            return out

        rows = [
            self._ep_row(day, cfg)
            for day in range(start - 1, end + 1)
        ]

        # 每只股票的时间序列连续存放，避免逐股回归反复跨列访问内存。
        ep = np.stack([row[0] for row in rows], axis=1)
        ind = np.stack([row[1] for row in rows], axis=1)

        for day in list(self._rows):
            if day < start - 1 or day > end:
                del self._rows[day]

        delta_ep = np.diff(ep, axis=1)[:, :-1]
        delta_ind = np.diff(ind, axis=1)[:, :-1]

        valid = (
            np.isfinite(delta_ep)
            & np.isfinite(ep[:, :-2])
            & np.isfinite(ind[:, :-2])
            & np.isfinite(delta_ind)
        )

        # 当日 EP 或行业中位数无效时，不生成信号。
        eligible = (
            np.isfinite(ep[:, -1])
            & np.isfinite(ind[:, -1])
            & (ind[:, -1] != 0)
            & (valid.sum(axis=1) >= cfg.min_observations)
        )

        for stock in np.flatnonzero(eligible):
            y, z = ep[stock], ind[stock]

            # 当日只用于最终信号，不参与回归拟合。
            mask = valid[stock]
            target = delta_ep[stock, mask]

            design = np.column_stack((
                np.ones(len(target)),
                y[:-2][mask],
                z[:-2][mask],
                delta_ind[stock, mask]
            ))

            beta, _, rank, _ = np.linalg.lstsq(
                design, target, rcond=None
            )

            # 修正：提取完整 ECM 回归系数。
            c, a, b, d = beta

            if rank < 4 or abs(a) <= cfg.denominator_tolerance:
                continue

            # 修正：长期均衡 EP 必须包含回归截距。
            estimate = -(c + b * z[-1]) / a

            if (
                np.isfinite(estimate)
                and abs(estimate) > cfg.denominator_tolerance
            ):
                value = (y[-1] - estimate) / estimate

                if np.isfinite(value):
                    out[stock] = value

        return out


def main(root="Z:/"):
    """IDE 入口：保存指定历史区间的原始因子，逐日显示进度。"""
    from GetData import DataPool

    ROOT = Path(root)
    PARAMS = EPDRConfig()

    with DataPool(ROOT, asset="stock") as localdata:
        factor = EPDRFactor(PARAMS, localdata=localdata)
        return run_history(
            factor, "2010-01-01", "2026-09-30", save=True
        )


if __name__ == "__main__":
    import os

    _LINUX_ROOT = Path("/data/shanghai/xujiayi/workflow/data")
    _WINDOWS_ROOT = Path("Z:/")

    ROOT = Path(
        os.environ.get(
            "RESEARCH_DATA_ROOT",
            _WINDOWS_ROOT if os.name == "nt" else _LINUX_ROOT,
        )
    )

    main(ROOT)