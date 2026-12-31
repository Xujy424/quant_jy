"""Read normalized per-day Level-2 order, trade and cancel parquet files."""
from pathlib import Path

import numpy as np
import polars as pl


EVENT_NAMES = ("add_buy", "add_sell", "cancel_buy", "cancel_sell",
               "trade_buy", "trade_sell", "up", "down")


def _seconds(values):
    """Convert Polars Time values to seconds since midnight."""
    if values.dtype == pl.Time:
        return values.cast(pl.Int64).to_numpy().astype(np.float64) / 1e9
    parsed = values.cast(pl.String).str.to_time(strict=False)
    return parsed.cast(pl.Int64).to_numpy().astype(np.float64) / 1e9


class L2DayReader:
    def __init__(self, localdata, *, root=None, batch_size=32):
        self.localdata = localdata
        self.axis = localdata.axis
        self.root = Path(root) if root else Path(localdata.root) / localdata.asset / "l2"
        self.batch_size = int(batch_size)
        self._active_batch = None
        self._cache = {}

    def read(self, day, ticker):
        date = str(self.axis.trade_dates[self.axis.date_position(day)]).replace("-", "")
        folder = self.root / "proc" / date
        code = int(str(ticker).zfill(6))
        exchange = "sh" if str(code).startswith("6") else "sz"
        position = int(self.axis.tick_positions(str(code))[0])
        batch = position // self.batch_size
        batch_key = (date, exchange, batch)
        if batch_key != self._active_batch:
            self._cache.clear()
            self._active_batch = batch_key
        if batch_key not in self._cache:
            lo = batch * self.batch_size
            codes = [int(x) for x in self.axis.ticks[lo:lo + self.batch_size]
                     if ("sh" if str(x).zfill(6).startswith("6") else "sz") == exchange]
            self._cache[batch_key] = self._load_batch(folder, exchange, codes)
        return self._cache[batch_key].get(code)

    def _load_batch(self, folder, exchange, codes):
        paths = [folder / f"{exchange}{suffix}.pq" for suffix in ("wt", "cj", "cancel")]
        if not all(p.is_file() for p in paths):
            return {}
        frames = []
        for path in paths:
            try:
                frames.append(pl.scan_parquet(path).filter(pl.col("SecurityID").is_in(codes)).collect(engine="streaming"))
            except (pl.exceptions.ColumnNotFoundError, pl.exceptions.ComputeError):
                return {}
        records = {}
        by_security = []
        for frame in frames:
            by_security.append({int(g["SecurityID"][0]): g for g in frame.partition_by("SecurityID", maintain_order=True)})
        for code in codes:
            rows = []
            wt, cj, cancel = [groups.get(code, pl.DataFrame()) for groups in by_security]

            def append(frame, side_col, typ, *, price_col="Price", qty_col="OrderQty"):
                if frame.is_empty() or "TransactTime" not in frame.columns:
                    return
                required = [side_col, price_col, qty_col, "TransactTime"]
                if any(c not in frame.columns for c in required):
                    return
                sec = _seconds(frame["TransactTime"])
                side = frame[side_col].cast(pl.Int8, strict=False).fill_null(0).to_numpy()
                price = frame[price_col].cast(pl.Float64, strict=False).fill_null(float("nan")).to_numpy()
                qty = frame[qty_col].cast(pl.Float64, strict=False).fill_null(float("nan")).to_numpy()
                valid = np.isfinite(sec) & np.isfinite(price) & (price > 0) & np.isfinite(qty) & (qty > 0) & np.isin(side, [1, -1])
                # Continuous auction only; excludes opening and closing call auctions.
                tod = sec % 86400
                valid &= ((tod > 9 * 3600 + 30 * 60) & (tod <= 11 * 3600 + 30 * 60)) | ((tod >= 13 * 3600) & (tod < 14 * 3600 + 57 * 60))
                indices = np.where(valid)[0]
                if len(indices):
                    rows.append((sec[indices], side[indices], price[indices], qty[indices], np.full(len(indices), typ, dtype=np.int8)))

            append(wt, "Side", 0)
            append(cj, "Side", 1)
            # SH cancel rows carry Side and actual remaining cancel quantity.
            append(cancel, "Side", 2)
            if not rows:
                continue
            out = {key: np.concatenate([row[i] for row in rows]) for i, key in enumerate(("time", "side", "price", "qty", "event"))}
            order = np.lexsort((out["event"], out["time"]))
            records[code] = {key: value[order] for key, value in out.items()}
        return records


def event_stream(data, types, *, amount_threshold=None):
    """Map normalized events to Hawkes type IDs: add=0, trade=1, cancel=2.

    ``types`` is a sequence of (event_kind, side) pairs, with event_kind in
    add/trade/cancel. Returns time in seconds from the first continuous event,
    type IDs, event amounts and sides.
    """
    if data is None or not len(data["time"]):
        return None
    keys = {"add": 0, "trade": 1, "cancel": 2}
    chosen_t, chosen_k, chosen_a, chosen_s = [], [], [], []
    for idx, (kind, side) in enumerate(types):
        mask = (data["event"] == keys[kind]) & (data["side"] == side)
        if amount_threshold is not None:
            mask &= data["price"] * data["qty"] >= amount_threshold
        chosen_t.append(data["time"][mask]); chosen_k.append(np.full(mask.sum(), idx, dtype=np.int16))
        chosen_a.append((data["price"] * data["qty"])[mask]); chosen_s.append(data["side"][mask])
    t = np.concatenate(chosen_t) if chosen_t else np.array([])
    k = np.concatenate(chosen_k) if chosen_k else np.array([], dtype=np.int16)
    amount = np.concatenate(chosen_a) if chosen_a else np.array([])
    side = np.concatenate(chosen_s) if chosen_s else np.array([], dtype=np.int8)
    order = np.argsort(t, kind="stable")
    if not len(t):
        return None
    # Keep the lunch break in elapsed time so Hawkes memory decays across it.
    session_start = 9 * 3600 + 30 * 60
    session_end = 14 * 3600 + 57 * 60
    return t[order] - session_start, k[order], amount[order], side[order], float(session_end - session_start)

