"""Local disclosure events and vectorized point-in-time quarterly profit lookup."""
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl


def read_events(localdata):
    path = Path(localdata.root) / localdata.asset / "fundamental/profit/events.parquet"
    return (pl.read_parquet(path)
            .rename({"value": "profit", "source_priority": "priority"})
            .with_columns(pl.col("end_date", "publish_date").cast(pl.Date))
            .with_columns((pl.col("end_date").dt.year() * 4
                           + pl.col("end_date").dt.month() // 3 - 1)
                          .cast(pl.Int32).alias("period")))


def latest_events(events, asof):
    """Use the latest PIT period, strictly after the disclosure date like ROE."""
    return (events.filter(pl.col("publish_date") < pd.Timestamp(asof).date())
            .sort(["tick", "period", "priority", "publish_date", "id"])
            .unique(["tick", "period"], keep="last", maintain_order=True)
            .unique("tick", keep="last", maintain_order=True)
            .with_row_index("event"))


def quarterly_history(events, targets, quarters):
    """Each row is one target's single-quarter history, oldest to newest.

    Match each cumulative value to its version available at that target's
    disclosure, using a grouped as-of join rather than a daily dense panel.
    One extra cumulative quarter is needed to difference the oldest quarter.
    """
    if targets.is_empty():
        return np.empty((0, quarters))
    requests = (targets.select("event", "tick", "period", "publish_date")
                .with_columns(pl.int_ranges(pl.col("period") - quarters,
                                            pl.col("period") + 1).alias("lookup"))
                .explode("lookup").drop("period").rename({"lookup": "period"})
                .with_columns(pl.col("period").cast(events.schema["period"])))
    # At a given date prefer actual reports over guidance, then the latest ID.
    source = (events.sort(["priority", "id"])
              .unique(["tick", "period", "publish_date"], keep="last")
              .select("tick", "period", "publish_date", "profit")
              .sort("publish_date"))
    matched = (requests.sort("publish_date").join_asof(
        source, on="publish_date", by=["tick", "period"],
        strategy="backward", check_sortedness=False)
        .sort(["event", "period"]))
    cumulative = matched["profit"].to_numpy().reshape(-1, quarters + 1)
    periods = matched["period"].to_numpy().reshape(-1, quarters + 1)[:, 1:]
    return np.where(periods % 4 == 0, cumulative[:, 1:],
                    cumulative[:, 1:] - cumulative[:, :-1])


def align(axis, targets, values):
    out = np.full(axis.tick_count, np.nan, dtype=np.float32)
    positions = np.array([axis._tick_positions.get(t, -1) for t in targets["tick"]])
    valid = (positions >= 0) & np.isfinite(values)
    out[positions[valid]] = values[valid]
    return out


def event_values(targets, cache, calculate):
    """A disclosure's inputs are frozen: only evaluate newly selected events."""
    keys = list(targets.select("tick", "period", "publish_date", "priority", "id", "profit").iter_rows())
    missing = [i for i, key in enumerate(keys) if key not in cache]
    if missing:
        pending = targets[missing].drop("event").with_row_index("event")
        for i, value in zip(missing, calculate(pending)):
            cache[keys[i]] = value
    return np.array([cache[key] for key in keys])
