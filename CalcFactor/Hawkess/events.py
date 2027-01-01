"""Read normalized per-day Level-2 order, trade and cancel parquet files."""
from pathlib import Path
from datetime import time
from collections import defaultdict
import os
from time import perf_counter

import numpy as np
import polars as pl


def _seconds(values):
    """Convert Polars Time values to seconds since midnight."""
    if values.dtype == pl.Time:
        return values.cast(pl.Int64).to_numpy().astype(np.float64) / 1e9
    parsed = values.cast(pl.String).str.to_time(strict=False)
    return parsed.cast(pl.Int64).to_numpy().astype(np.float64) / 1e9


def continuous_time_expr(column="TransactTime"):
    clock=pl.col(column)
    return (clock.is_between(time(9,30),time(11,30),closed="right")
            |clock.is_between(time(13),time(14,57),closed="left"))


class L2DayReader:
    def __init__(self, localdata, *, root=None, batch_size=2048):
        self.localdata = localdata
        self.axis = localdata.axis
        self.root = Path(root) if root else Path(localdata.root) / localdata.asset / "l2"
        self.batch_size = int(batch_size)
        self._active_batch = None
        self._cache = {}
        self._summary_cache = {}
        self._snapshot_cache = {}

    def daily_summary(self, day):
        """Polars aggregate of per-security event counts and notionals.

        This avoids materializing every row as NumPy for daily flow factors.
        The long event tables are filtered and reduced by Polars first; only a
        few summary rows per instrument are converted to Python objects.
        """
        date = str(self.axis.trade_dates[self.axis.date_position(day)]).replace("-", "")
        if date in self._summary_cache:
            return self._summary_cache[date]
        aggregates = []
        clock = pl.col("TransactTime")
        continuous = (clock.is_between(time(9, 30), time(11, 30), closed="right")
                      | clock.is_between(time(13), time(14, 57), closed="left"))
        for exchange in ("sh", "sz"):
            folder = self.root / "proc" / date
            for suffix, event in (("wt", 0), ("cj", 1), ("cancel", 2)):
                path = folder / f"{exchange}{suffix}.pq"
                if not path.is_file():
                    self._summary_cache[date] = None
                    return None
                part = (pl.scan_parquet(path)
                        .filter(continuous & pl.col("Side").is_in([1, -1])
                                & pl.col("Price").is_finite() & (pl.col("Price") > 0)
                                & pl.col("OrderQty").is_finite() & (pl.col("OrderQty") > 0))
                        .select("SecurityID", pl.col("Side").cast(pl.Int8),
                                pl.lit(event, dtype=pl.Int8).alias("event"),
                                (pl.col("Price") * pl.col("OrderQty")).alias("amount"))
                        .group_by("SecurityID", "event", "Side")
                        .agg(pl.len().alias("count"), pl.col("amount").sum().alias("amount"))
                        .collect(engine="streaming"))
                aggregates.append(part)
        long = pl.concat(aggregates, how="vertical_relaxed")
        summary = defaultdict(dict)
        for row in long.iter_rows(named=True):
            summary[int(row["SecurityID"])][(int(row["event"]), int(row["Side"]))] = (
                int(row["count"]), float(row["amount"]))
        result = dict(summary)
        self._summary_cache[date] = result
        if len(self._summary_cache) > 3:
            self._summary_cache.pop(next(iter(self._summary_cache)))
        return result

    def daily_order_summary(self, day):
        """Polars order-key joins for F20 execution and cancellation ratios."""
        date = str(self.axis.trade_dates[self.axis.date_position(day)]).replace("-", "")
        result = defaultdict(dict)
        keys=["ChannelNo","SecurityID","ApplSeqNum","Side"]
        for exchange in ("sh","sz"):
            folder=self.root/"proc"/date
            paths={kind:folder/f"{exchange}{kind}.pq" for kind in ("wt","cj","cancel")}
            if not all(path.is_file() for path in paths.values()): return None
            orders=(pl.scan_parquet(paths["wt"])
                    .select("ChannelNo","SecurityID","ApplSeqNum",pl.col("Side").cast(pl.Int8),
                            pl.col("Price").cast(pl.Float64).alias("InitPrice"),
                            pl.col("OrderQty").cast(pl.Float64).alias("InitQty"))
                    .filter(pl.col("InitPrice").is_finite()&(pl.col("InitPrice")>0)
                            &pl.col("InitQty").is_finite()&(pl.col("InitQty")>0)))
            # A transaction can execute both its bid-side and offer-side order.
            trades=pl.scan_parquet(paths["cj"]).filter(continuous_time_expr())
            fill_legs=pl.concat([
                trades.select("ChannelNo","SecurityID",pl.col("BidApplSeqNum").alias("ApplSeqNum"),
                              pl.lit(1,dtype=pl.Int8).alias("Side"),pl.col("OrderQty").cast(pl.Float64).alias("FilledQty"),
                              (pl.col("Price")*pl.col("OrderQty")).cast(pl.Float64).alias("FillCash")),
                trades.select("ChannelNo","SecurityID",pl.col("OfferApplSeqNum").alias("ApplSeqNum"),
                              pl.lit(-1,dtype=pl.Int8).alias("Side"),pl.col("OrderQty").cast(pl.Float64).alias("FilledQty"),
                              (pl.col("Price")*pl.col("OrderQty")).cast(pl.Float64).alias("FillCash"))
            ],how="vertical_relaxed").filter(pl.col("ApplSeqNum").is_not_null()&(pl.col("ApplSeqNum")!=0))
            cancels=pl.scan_parquet(paths["cancel"]).filter(continuous_time_expr())
            cancel_legs=pl.concat([
                cancels.select("ChannelNo","SecurityID",pl.col("BidApplSeqNum").alias("ApplSeqNum"),
                               pl.lit(1,dtype=pl.Int8).alias("Side"),pl.col("OrderQty").cast(pl.Float64).alias("CancelQty")),
                cancels.select("ChannelNo","SecurityID",pl.col("OfferApplSeqNum").alias("ApplSeqNum"),
                               pl.lit(-1,dtype=pl.Int8).alias("Side"),pl.col("OrderQty").cast(pl.Float64).alias("CancelQty"))
            ],how="vertical_relaxed").filter(pl.col("ApplSeqNum").is_not_null()&(pl.col("ApplSeqNum")!=0))
            initial=(orders.group_by("SecurityID","Side").agg(
                pl.col("InitQty").sum().alias("initial_qty"),
                (pl.col("InitPrice")*pl.col("InitQty")).sum().alias("initial_amount")))
            fills=(fill_legs.join(orders,on=keys,how="inner")
                   .group_by("SecurityID","Side").agg(
                       pl.col("FilledQty").sum().alias("fill_qty"),
                       pl.col("FillCash").sum().alias("fill_cash"),
                       (pl.col("InitPrice")*pl.col("FilledQty")).sum().alias("fill_at_init_price")))
            cxl=(cancel_legs.join(orders,on=keys,how="inner")
                 .group_by("SecurityID","Side").agg(
                     pl.col("CancelQty").sum().alias("cancel_qty"),
                     (pl.col("InitPrice")*pl.col("CancelQty")).sum().alias("cancel_at_init_price")))
            merged=initial.join(fills,on=["SecurityID","Side"],how="left").join(cxl,on=["SecurityID","Side"],how="left").fill_null(0).collect(engine="streaming")
            for row in merged.iter_rows(named=True):
                code=int(row["SecurityID"]); side=int(row["Side"])
                result[code][side]={k:float(row[k]) for k in (
                    "initial_qty","initial_amount","fill_qty","fill_cash","fill_at_init_price",
                    "cancel_qty","cancel_at_init_price")}
        return dict(result)

    def daily_large_summary(self,day,quantile=.9):
        """Large added/canceled/aggressor notionals using per-stock event quantiles."""
        date=str(self.axis.trade_dates[self.axis.date_position(day)]).replace("-","")
        output=defaultdict(dict)
        for exchange in ("sh","sz"):
            folder=self.root/"proc"/date
            for suffix,event in (("wt",0),("cancel",1),("cj",2)):
                path=folder/f"{exchange}{suffix}.pq"
                if not path.is_file(): return None
                source=(pl.scan_parquet(path)
                        .filter(continuous_time_expr()&pl.col("Side").is_in([1,-1])
                                &pl.col("Price").is_finite()&(pl.col("Price")>0)
                                &pl.col("OrderQty").is_finite()&(pl.col("OrderQty")>0))
                        .select("SecurityID",pl.col("Side").cast(pl.Int8),
                                pl.lit(event,dtype=pl.Int8).alias("event"),
                                (pl.col("Price")*pl.col("OrderQty")).alias("amount")))
                threshold=(source.group_by("SecurityID","event")
                           .agg(pl.col("amount").quantile(quantile).alias("threshold")))
                grouped=(source.join(threshold,on=["SecurityID","event"],how="inner")
                         .filter(pl.col("amount")>=pl.col("threshold"))
                         .group_by("SecurityID","event","Side")
                         .agg(pl.col("amount").sum().alias("amount"))
                         .collect(engine="streaming"))
                for row in grouped.iter_rows(named=True):
                    output[int(row["SecurityID"])][(int(row["event"]),int(row["Side"]))]=float(row["amount"])
        return dict(output)

    def daily_large_stock(self,day,quantile=.9):
        """Remaining quantity on initially large passive orders after fills/cancels."""
        date=str(self.axis.trade_dates[self.axis.date_position(day)]).replace("-","")
        output=defaultdict(dict)
        keys=["ChannelNo","SecurityID","ApplSeqNum","Side"]
        for exchange in ("sh","sz"):
            folder=self.root/"proc"/date
            paths={kind:folder/f"{exchange}{kind}.pq" for kind in ("wt","cj","cancel")}
            if not all(path.is_file() for path in paths.values()): return None
            orders=(pl.scan_parquet(paths["wt"])
                    .select("ChannelNo","SecurityID","ApplSeqNum",pl.col("Side").cast(pl.Int8),
                            pl.col("Price").cast(pl.Float64).alias("InitPrice"),
                            pl.col("OrderQty").cast(pl.Float64).alias("InitQty"))
                    .filter(pl.col("InitPrice").is_finite()&(pl.col("InitPrice")>0)
                            &pl.col("InitQty").is_finite()&(pl.col("InitQty")>0))
                    .with_columns((pl.col("InitPrice")*pl.col("InitQty")).alias("InitAmount")))
            cutoff=orders.group_by("SecurityID","Side").agg(
                pl.col("InitAmount").quantile(quantile).alias("cutoff"))
            big=orders.join(cutoff,on=["SecurityID","Side"],how="inner").filter(pl.col("InitAmount")>=pl.col("cutoff"))
            trades=pl.scan_parquet(paths["cj"]).filter(continuous_time_expr())
            fills=pl.concat([
                trades.select("ChannelNo","SecurityID",pl.col("BidApplSeqNum").alias("ApplSeqNum"),pl.lit(1,dtype=pl.Int8).alias("Side"),pl.col("OrderQty").cast(pl.Float64).alias("qty")),
                trades.select("ChannelNo","SecurityID",pl.col("OfferApplSeqNum").alias("ApplSeqNum"),pl.lit(-1,dtype=pl.Int8).alias("Side"),pl.col("OrderQty").cast(pl.Float64).alias("qty"))
            ],how="vertical_relaxed").filter(pl.col("ApplSeqNum").is_not_null()&(pl.col("ApplSeqNum")!=0))
            cancels=pl.scan_parquet(paths["cancel"]).filter(continuous_time_expr())
            cxl=pl.concat([
                cancels.select("ChannelNo","SecurityID",pl.col("BidApplSeqNum").alias("ApplSeqNum"),pl.lit(1,dtype=pl.Int8).alias("Side"),pl.col("OrderQty").cast(pl.Float64).alias("qty")),
                cancels.select("ChannelNo","SecurityID",pl.col("OfferApplSeqNum").alias("ApplSeqNum"),pl.lit(-1,dtype=pl.Int8).alias("Side"),pl.col("OrderQty").cast(pl.Float64).alias("qty"))
            ],how="vertical_relaxed").filter(pl.col("ApplSeqNum").is_not_null()&(pl.col("ApplSeqNum")!=0))
            init=big.group_by("SecurityID","Side").agg(pl.col("InitQty").sum().alias("init"))
            fill=fills.join(big.select(keys),on=keys,how="inner").group_by("SecurityID","Side").agg(pl.col("qty").sum().alias("filled"))
            cancel=cxl.join(big.select(keys),on=keys,how="inner").group_by("SecurityID","Side").agg(pl.col("qty").sum().alias("canceled"))
            totals=init.join(fill,on=["SecurityID","Side"],how="left").join(cancel,on=["SecurityID","Side"],how="left").fill_null(0).with_columns((pl.col("init")-pl.col("filled")-pl.col("canceled")).alias("remaining")).collect(engine="streaming")
            for row in totals.iter_rows(named=True): output[int(row["SecurityID"])][int(row["Side"])]=float(row["remaining"])
        return dict(output)

    def read(self, day, ticker, *, event_kinds=("add", "trade", "cancel"),
             snapshot_interval=None, snapshot_topn=10):
        date = str(self.axis.trade_dates[self.axis.date_position(day)]).replace("-", "")
        folder = self.root / "proc" / date
        code = int(str(ticker).zfill(6))
        exchange = "sh" if str(code).startswith("6") else "sz"
        event_kinds = tuple(sorted(set(event_kinds)))
        position = int(self.axis.tick_positions(str(code))[0])
        batch = position // self.batch_size
        batch_key = (date, exchange, batch, event_kinds)
        active_group = (date, batch, event_kinds)
        if active_group != self._active_batch:
            self._cache.clear()
            self._active_batch = active_group
        if batch_key not in self._cache:
            lo = batch * self.batch_size
            codes = [int(x) for x in self.axis.ticks[lo:lo + self.batch_size]
                     if ("sh" if str(x).zfill(6).startswith("6") else "sz") == exchange]
            profile = os.getenv("HAWKESS_PROFILE") == "1"
            started = perf_counter() if profile else 0.0
            if profile:
                print(f"\\n[L2 batch start] date={date} exchange={exchange} batch={batch} "
                      f"stocks={len(codes)} files={','.join(event_kinds)}", flush=True)
            self._cache[batch_key] = self._load_batch(folder, exchange, codes, event_kinds)
            if profile:
                print(f"[L2 batch done] date={date} exchange={exchange} batch={batch} "
                      f"seconds={perf_counter() - started:.2f} stocks_with_events={len(self._cache[batch_key])}",
                      flush=True)
        base = self._cache[batch_key].get(code)
        if snapshot_interval is None:
            return base
        snap = self.read_snapshot(day, code, interval=snapshot_interval, topn=snapshot_topn)
        if snap is None:
            return base
        if base is None:
            base = {"time": np.array([]), "side": np.array([], dtype=np.int8),
                    "price": np.array([]), "qty": np.array([]), "event": np.array([], dtype=np.int8)}
        return {**base, "snapshot_time": snap[0], "snapshot_direction": snap[1], "snapshot_jump": snap[2]}

    def read_snapshot(self, day, ticker, *, interval="1m", topn=10):
        """Read top-of-book mids, generating the requested snapshot if absent."""
        from UpdateData.level2.generate_bar_snapshot_v2 import update_snapshot

        date = str(self.axis.trade_dates[self.axis.date_position(day)]).replace("-", "")
        folder = self.root / "proc" / date
        code = int(str(ticker).zfill(6))
        exchange = "sh" if str(code).startswith("6") else "sz"
        path = folder / f"{exchange}_shot_{interval}.pq"
        if not path.is_file():
            required = [folder / f"{exchange}{suffix}.pq" for suffix in ("wt", "cj", "cancel")]
            if not all(p.is_file() for p in required):
                return None
            # The updater writes both exchanges and uses right-closed bar ends.
            update_snapshot(self.root, date, interval, topn)
        if not path.is_file():
            return None
        position = int(self.axis.tick_positions(str(code))[0])
        batch = position // self.batch_size
        cache_key = (date, exchange, interval, batch)
        if cache_key not in self._snapshot_cache:
            lo = batch * self.batch_size
            codes = [int(x) for x in self.axis.ticks[lo:lo + self.batch_size]
                     if ("sh" if str(x).zfill(6).startswith("6") else "sz") == exchange]
            loaded = (pl.scan_parquet(path)
                      .filter(pl.col("SecurityID").is_in(codes))
                      .select("SecurityID", "BarTime", "BidPrice1", "AskPrice1")
                      .sort(["SecurityID", "BarTime"])
                      .collect(engine="streaming"))
            self._snapshot_cache.clear()
            self._snapshot_cache[cache_key] = {
                int(group["SecurityID"][0]): group
                for group in loaded.partition_by("SecurityID", maintain_order=True)
            }
        frame = self._snapshot_cache[cache_key].get(code)
        if frame is None:
            return None
        frame = frame.select("BarTime", "BidPrice1", "AskPrice1")
        if frame.is_empty():
            return None
        times = _seconds(frame["BarTime"])
        bid = frame["BidPrice1"].cast(pl.Float64, strict=False).fill_null(float("nan")).to_numpy()
        ask = frame["AskPrice1"].cast(pl.Float64, strict=False).fill_null(float("nan")).to_numpy()
        mid = (bid + ask) / 2.0
        valid = np.isfinite(times) & np.isfinite(mid) & (mid > 0)
        times, mid = times[valid], mid[valid]
        if len(times) < 2:
            return None
        session = times >= 13 * 3600
        continuous = (((times > 9 * 3600 + 30 * 60) & (times <= 11 * 3600 + 30 * 60))
                      | ((times >= 13 * 3600) & (times < 14 * 3600 + 57 * 60)))
        same_session = (session[1:] == session[:-1]) & continuous[1:] & continuous[:-1]
        change = np.diff(np.log(mid))
        keep = same_session & np.isfinite(change) & (change != 0)
        event_time = times[1:][keep]
        direction = np.where(change[keep] > 0, 3, 4).astype(np.int8)
        jump = np.abs(change[keep])
        return event_time, direction, jump

    def _load_batch(self, folder, exchange, codes, event_kinds=("add", "trade", "cancel")):
        file_specs = (("add", "wt", 0), ("trade", "cj", 1), ("cancel", "cancel", 2))
        selected = [(kind, folder / f"{exchange}{suffix}.pq", event)
                    for kind, suffix, event in file_specs if kind in event_kinds]
        paths = [path for _, path, _ in selected]
        if not all(p.is_file() for p in paths):
            return {}
        columns = ["SecurityID", "TransactTime", "Side", "Price", "OrderQty"]
        frames = [
            pl.scan_parquet(path)
            .filter(pl.col("SecurityID").is_in(codes) & continuous_time_expr()
                    & pl.col("Side").is_in([1, -1]))
            .select(columns)
            .collect(engine="streaming")
            for _, path, _ in selected
        ]
        records = {}
        by_kind = {
            kind: {int(g["SecurityID"][0]): g
                   for g in frame.partition_by("SecurityID", maintain_order=True)}
            for (kind, _, _), frame in zip(selected, frames)
        }
        for code in codes:
            rows = []
            wt = by_kind.get("add", {}).get(code, pl.DataFrame())
            cj = by_kind.get("trade", {}).get(code, pl.DataFrame())
            cancel = by_kind.get("cancel", {}).get(code, pl.DataFrame())

            def append(frame, side_col, typ, *, price_col="Price", qty_col="OrderQty"):
                if frame.is_empty():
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

            if "add" in event_kinds:
                append(wt, "Side", 0)
            if "trade" in event_kinds:
                append(cj, "Side", 1)
            # SH cancel rows carry Side and actual remaining cancel quantity.
            if "cancel" in event_kinds:
                append(cancel, "Side", 2)
            if not rows:
                continue
            out = {key: np.concatenate([row[i] for row in rows]) for i, key in enumerate(("time", "side", "price", "qty", "event"))}
            order = np.lexsort((out["event"], out["time"]))
            records[code] = {key: value[order] for key, value in out.items()}
        return records


def event_stream(data, types):
    """Map normalized events to Hawkes type IDs: add=0, trade=1, cancel=2.

    ``types`` is a sequence of (event_kind, side) pairs, with event_kind in
    add/trade/cancel. Returns time in seconds from the first continuous event,
    type IDs, event amounts and sides.
    """
    if data is None or (not len(data["time"]) and not len(data.get("snapshot_time", []))):
        return None
    keys = {"add": 0, "trade": 1, "cancel": 2,
            "price_up": 3, "price_down": 4}
    chosen_t, chosen_k, chosen_a, chosen_s = [], [], [], []
    for idx, item in enumerate(types):
        kind, side = item[:2]
        threshold = item[2] if len(item) > 2 else None
        if kind in {"price_up", "price_down"}:
            if "snapshot_time" not in data:
                chosen_t.append(np.array([])); chosen_k.append(np.array([], dtype=np.int16))
                chosen_a.append(np.array([])); chosen_s.append(np.array([], dtype=np.int8))
                continue
            direction_code = keys[kind]
            mask = data["snapshot_direction"] == direction_code
            chosen_t.append(data["snapshot_time"][mask])
            chosen_k.append(np.full(mask.sum(), idx, dtype=np.int16))
            chosen_a.append(data["snapshot_jump"][mask])
            chosen_s.append(np.zeros(mask.sum(), dtype=np.int8))
            continue
        mask = (data["event"] == keys[kind]) & (data["side"] == side)
        if threshold is not None:
            event_amount = data["price"] * data["qty"]
            if isinstance(threshold, tuple):
                mask &= (event_amount >= threshold[0]) & (event_amount < threshold[1])
            else:
                mask &= event_amount >= threshold
        chosen_t.append(data["time"][mask]); chosen_k.append(np.full(mask.sum(), idx, dtype=np.int16))
        chosen_a.append((data["price"] * data["qty"])[mask]); chosen_s.append(data["side"][mask])
    t = np.concatenate(chosen_t) if chosen_t else np.array([])
    k = np.concatenate(chosen_k) if chosen_k else np.array([], dtype=np.int16)
    amount = np.concatenate(chosen_a) if chosen_a else np.array([])
    side = np.concatenate(chosen_s) if chosen_s else np.array([], dtype=np.int8)
    if not len(t):
        return None
    order = np.argsort(t, kind="stable")
    # Keep the lunch break in elapsed time so Hawkes memory decays across it.
    session_start = 9 * 3600 + 30 * 60
    session_end = 14 * 3600 + 57 * 60
    return t[order] - session_start, k[order], amount[order], side[order], float(session_end - session_start)

