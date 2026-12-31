"""F1.S: sell-order self excitation integral."""
from CalcFactor.Hawkess.factor_base import HawkessFactor, HawkessConfig

class F1SellSelfExcitation(HawkessFactor):
    name = "hawkess_f1_s"
    factor_id = "F1.S"
    def value(self, fit, stream, params):
        return fit.excitation[1, 1]

def main(root=None, start=None, end=None, *, save=True, l2_root=None):
    from GetData import DataPool
    from UpdateData.config import ROOT
    from CalcFactor.base.run import run_history
    with DataPool(ROOT if root is None else root, asset="stock") as localdata:
        dates = localdata.axis.trade_dates
        factor = F1SellSelfExcitation(HawkessConfig(), localdata=localdata, l2_root=l2_root)
        return run_history(factor, dates[0] if start is None else start, dates[-1] if end is None else end, save=save)

if __name__ == "__main__": main(start="2024-01-01", end="2026-09-30")
