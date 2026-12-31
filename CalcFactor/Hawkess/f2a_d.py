"""F2a.D: buy versus sell net excitation, row sum minus column sum."""
from CalcFactor.Hawkess.factor_base import HawkessFactor, HawkessConfig

class F2aNetExcitationDifference(HawkessFactor):
    name = "hawkess_f2a_d"
    factor_id = "F2a.D"
    def value(self, fit, stream, params):
        a = fit.excitation
        buy_net = a[0, 0] - a[1, 0]
        sell_net = a[1, 1] - a[0, 1]
        return buy_net - sell_net

def main(root=None, start=None, end=None, *, save=True, l2_root=None):
    from GetData import DataPool
    from UpdateData.config import ROOT
    from CalcFactor.base.run import run_history
    with DataPool(ROOT if root is None else root, asset="stock") as localdata:
        dates = localdata.axis.trade_dates
        factor = F2aNetExcitationDifference(HawkessConfig(), localdata=localdata, l2_root=l2_root)
        return run_history(factor, dates[0] if start is None else start, dates[-1] if end is None else end, save=save)

if __name__ == "__main__": main(start="2024-01-01", end="2026-09-30")
