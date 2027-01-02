"""Generate CostTrace metadata without materializing feature datasets."""
from dataclasses import dataclass
import json
from pathlib import Path



@dataclass
class CostTraceConfig:
    root: Path | None = None
    lookback: int = 40
    chip_bins: int = 96
    chip_limit: float = .7
    history_bins: int = 512
    history_limit: float = 3.5
    max_events: int = 4
    event_radius: int = 20
    event_bins: int = 64
    minute_slots: int = 241
    daily_volume_scale: float = .001
    daily_amount_scale: float = .001
    reconciliation_rtol: float = .01


def prepare(output=None):
    """Write field declarations only; raw arrays remain in localdata."""
    output = Path(output) if output else Path(__file__).with_name("costtrace_metadata.json")
    daily = {"close": "close_adj", "volume": "volume", "amount": "amount",
             "low": "low_adj", "high": "high_adj", "turnover": "circ_turnover",
             "adjusting_factor": "adjusting_factor", "adjusting_const": "adjusting_const"}
    minute = {"minute_price": "close", "minute_volume": "volume", "minute_amount": "amount"}
    fields = {k: {"field": "d_essentials/"+v, "axes": ["date", "stock"]} for k,v in daily.items()}
    fields.update({k: {"field": "m_essentials/"+v, "axes": ["date", "minute", "stock"]} for k,v in minute.items()})
    # 复用其他模型的 VWAP 收益：收益文件已包含持有期，信号日只向后偏移一行。
    label_root = "stock/model_input/sjk"
    labels = {
        str(horizon): dict(file=f"{label_root}/{file}",
                           dates_file=f"{label_root}/factor_trade_dates.npy",
                           ticks_file=f"{label_root}/stock_tick.npy",
                           execution_lag=1, winsor=[.01, .99], normalization="cross_section_zscore")
        for horizon, file in ((1, "vwap_ret.bin"), (5, "vwap_ret_5.bin"))
    }
    meta = dict(source="localdata", features=fields, masks={}, labels=labels,
                active_field="basic/tradable_t", lookback=40)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return output


if __name__ == "__main__":
    prepare()
