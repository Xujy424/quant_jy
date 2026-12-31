"""F4.M.D: difference in first time moments of self-excitation kernels."""
from CalcFactor.Hawkess.factor_base import HawkessFactor, HawkessConfig

class F4PersistenceDifference(HawkessFactor):
    name = "hawkess_f4_m_d"
    factor_id = "F4.M.D"
    def value(self, fit, stream, params):
        tau = fit.decay_time
        return fit.excitation[0, 0] * tau - fit.excitation[1, 1] * tau

def main(root=None, start=None, end=None, *, save=True, l2_root=None):
    from GetData import DataPool
    from UpdateData.config import ROOT
    from CalcFactor.base.run import run_history
    with DataPool(ROOT if root is None else root, asset="stock") as localdata:
        dates = localdata.axis.trade_dates
        factor = F4PersistenceDifference(HawkessConfig(), localdata=localdata, l2_root=l2_root)
        return run_history(factor, dates[0] if start is None else start, dates[-1] if end is None else end, save=save)

if __name__ == "__main__": main(start="2024-01-01", end="2026-09-30")
