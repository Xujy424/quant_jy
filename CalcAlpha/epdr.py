"""行业相对盈利收益率：三年滚动 ECM，拟合区间不包含当日，半衰期不超过252日。"""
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
    max_half_life: int = 252

    def __post_init__(self):
        if self.years < 1 or self.min_observations < 5:
            raise ValueError("years 必须为正，min_observations 至少为 5")
        if self.denominator_tolerance <= 0:
            raise ValueError("denominator_tolerance 必须为正")
        if self.max_half_life <= 0:
            raise ValueError("max_half_life 必须为正")


class EPDRFactor(FactorBase):
    name = "ep_dr_HL252"
    log_transform = False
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
                    (pe > 0) if cfg.exclude_negative_ep or self.log_transform else (pe != 0)
                )
            )

            ind = np.full_like(ep, np.nan)
            for code in np.unique(industry[np.isfinite(industry)]):
                members = industry == code
                valid = members & np.isfinite(ep)
                if valid.any():
                    ind[members] = np.median(ep[valid])

            if self.log_transform:
                with np.errstate(divide="ignore", invalid="ignore"):
                    ep, ind = np.log(ep), np.log(ind)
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
            & (valid.sum(axis=1) >= cfg.min_observations)
        )

        stocks = np.flatnonzero(eligible)
        rho_max = 2.0 ** (-1.0 / cfg.max_half_life)
        # 分块批量 SVD，保留 lstsq 的秩阈值，避免正规方程放大条件数。
        for left in range(0, len(stocks), 128):
            idx = stocks[left:left + 128]
            y, z, mask = ep[idx], ind[idx], valid[idx]
            design = np.stack((np.ones_like(mask, dtype=float), y[:, :-2],
                               z[:, :-2], delta_ind[idx]), axis=-1)
            design = np.where(mask[..., None], design, 0.)
            target = np.where(mask, delta_ep[idx], 0.)
            q, r = np.linalg.qr(design, mode="reduced")
            u, singular, vh = np.linalg.svd(r, full_matrices=False)
            tolerance = (np.finfo(float).eps * np.maximum(mask.sum(axis=1), 4)
                         * singular[:, 0])
            full_rank = singular[:, -1] > tolerance
            inverse = np.divide(1., singular, out=np.zeros_like(singular),
                                where=singular > tolerance[:, None])
            reduced_target = np.einsum('nti,nt->ni', q, target)
            projected = np.einsum('nij,ni->nj', u, reduced_target) * inverse
            beta = np.einsum('nij,ni->nj', vh, projected)
            c, a, b, _ = beta.T
            # HL252：稳定收敛且均值回复半衰期不超过阈值。
            good = (full_rank & (np.abs(a) > cfg.denominator_tolerance)
                    & (np.abs(1.0 + a) <= rho_max))
            idx, y, z = idx[good], y[good], z[good]
            c, a, b = c[good, None], a[good, None], b[good, None]
            residual = y + (c + b * z) / a
            history, current = residual[:, :-1], residual[:, -1]
            finite = np.isfinite(history)
            count = finite.sum(axis=1)
            percentile = np.divide(
                (finite & (history <= current[:, None])).sum(axis=1), count,
                out=np.full(len(idx), np.nan), where=count > 0)
            out[idx] = np.where(np.isfinite(current), 2 * percentile - 1, np.nan)

        return out

    @staticmethod
    def _residual_percentile(y, z, c, a, b):
        """长期均衡偏离的历史分位数，不使用当日构建历史分布。"""
        historical = y[:-1] + (c + b * z[:-1]) / a
        historical = historical[np.isfinite(historical)]
        current = y[-1] + (c + b * z[-1]) / a
        if not len(historical) or not np.isfinite(current):
            return np.nan
        return 2.0 * np.mean(historical <= current) - 1.0


class LogEPDRFactor(EPDRFactor):
    """正 EP 取对数后的 ECM 长期偏离历史分位数。"""

    name = "log_ep_dr_HL252"
    log_transform = True


def main(root="Z:/", start="2010-01-01", end="2026-09-30", *, save=True):
    """IDE 入口：保存指定历史区间的原始因子，逐日显示进度。"""
    from GetData import DataPool

    ROOT = Path(root)
    PARAMS = EPDRConfig()

    with DataPool(ROOT, asset="stock") as localdata:
        results = {}
        for factor_cls in (EPDRFactor, LogEPDRFactor):
            factor = factor_cls(PARAMS, localdata=localdata)
            results[factor.name] = run_history(factor, start, end, save=save)
        return results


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
