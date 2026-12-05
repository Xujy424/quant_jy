"""Economic formula and disclosure-timing regression tests; no live database."""
from datetime import date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import polars as pl

from CalcAlpha.afsue import AFSUEConfig, AFSUEFactor, seasonal_weights
from CalcAlpha.tssue import standardized_surprise
from CalcAlpha.base.profit import latest_events, quarterly_history
from get_tmp_variables.base.PIT import prepare_quarterly_reports


def normalize_events(frame):
    raw = frame.rename({"profit": "value", "priority": "source_priority"}).to_pandas()
    events, _ = prepare_quarterly_reports(raw)
    return (pl.from_pandas(events).rename({"value": "profit", "source_priority": "priority"})
            .with_columns(pl.col("end_date", "publish_date").cast(pl.Date))
            .with_columns((pl.col("end_date").dt.year() * 4
                           + pl.col("end_date").dt.month() // 3 - 1).cast(pl.Int32).alias("period")))


class ProfitTests(unittest.TestCase):
    def test_tssue_excludes_current_and_requires_contiguous_history(self):
        q = np.arange(13, dtype=float) ** 2 + 10
        change = q[4:] - q[:-4]
        expected = (change[-1] - change[:-1].mean()) / change[:-1].std(ddof=1)
        self.assertAlmostEqual(standardized_surprise(q[None, :])[0], expected)
        q[2] = np.nan
        self.assertTrue(np.isnan(standardized_surprise(q[None, :])[0]))
        self.assertTrue(np.isnan(standardized_surprise(np.ones((1, 13)))[0]))

    def test_seasonality_and_negative_profit_fallback(self):
        # Four years with a stable 10/20/30/40% seasonal profile.
        all_q = np.tile([10., 20., 30., 40.], 5)
        rows = np.stack([all_q[q + 1:q + 17] for q in range(4)])
        np.testing.assert_allclose(seasonal_weights(rows, np.arange(4)), [.1, .2, .3, .4])
        rows[:, :12] = -1
        np.testing.assert_allclose(seasonal_weights(rows, np.arange(4)), .25)

    def test_quarter_lookup_freezes_versions_and_preserves_gaps(self):
        events = pl.DataFrame({
            'id': [1, 2, 3, 4], 'tick': ['000001'] * 4,
            'end_date': [date(2023, 3, 31), date(2023, 6, 30),
                         date(2023, 3, 31), date(2023, 12, 31)],
            'publish_date': [date(2023, 4, 20), date(2023, 8, 20),
                             date(2024, 4, 1), date(2024, 4, 20)],
            'profit': [10., 30., 100., 150.], 'priority': [1] * 4,
        }).pipe(normalize_events)
        target = latest_events(events, '2023-09-01')
        np.testing.assert_allclose(quarterly_history(events, target, 2), [[10., 20.]])
        target = latest_events(events, '2024-05-01')
        self.assertTrue(np.isnan(quarterly_history(events, target, 1)[0, 0]))

    def test_afsue_dispersion_and_strict_preannouncement_forecasts(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory) / 'stock/fundamental/profit'
            folder.mkdir(parents=True)
            events = pl.DataFrame({
                'id': [1], 'tick': ['000001'], 'end_date': [date(2023, 3, 31)],
                'publish_date': [date(2023, 4, 20)], 'profit': [40.], 'priority': [1],
            }).pipe(normalize_events)
            events.rename({'profit': 'value', 'priority': 'source_priority'}).write_parquet(folder / 'events.parquet')
            forecasts = pl.DataFrame({
                'id': [1, 2, 3, 4], 'tick': ['000001'] * 4,
                'organ_id': [1, 2, 1, 3],
                'create_date': [datetime(2023, 4, 1), datetime(2023, 4, 2),
                                datetime(2023, 4, 19), datetime(2023, 4, 20)],
                'entrytime': [datetime(2023, 4, 1), datetime(2023, 4, 2),
                              datetime(2023, 4, 20), datetime(2023, 4, 20)],
                'profit': [100., 140., 999., 999.],
            })
            axis = SimpleNamespace(tick_count=2, _tick_positions={'000001': 0, '000002': 1})
            data = SimpleNamespace(root=directory, asset='stock', axis=axis)
            factor = AFSUEFactor(AFSUEConfig(), localdata=data, connection=object())
            with patch("CalcAlpha.afsue.pl.read_database", return_value=forecasts) as query:
                factor.fetch("2023-04-30", AFSUEConfig())
                factor.fetch("2023-05-30", AFSUEConfig())
                self.assertEqual(query.call_count, 1)
            result = factor('2023-04-30')
            self.assertAlmostEqual(float(result[0]), (40 / .25 - 120) / np.std([100, 140], ddof=1), places=6)
            self.assertTrue(np.isnan(result[1]))
            # No later forecasts can change an already disclosed event.
            np.testing.assert_equal(factor('2023-05-30'), result)
            # Empty preannouncement window and one-institution samples have no scale.
            self.assertTrue(np.isnan(factor('2023-04-30', params=AFSUEConfig(forecast_days=1))[0]))
            self.assertTrue(np.isnan(factor('2023-04-30', params=AFSUEConfig(forecast_days=18))[0]))

    def test_first_disclosure_is_locked_like_roe(self):
        frame = pl.DataFrame({
            'id': [1, 2, 3], 'tick': ['000001'] * 3,
            'end_date': [date(2023, 3, 31)] * 3,
            'publish_date': [date(2023, 4, 10), date(2023, 4, 20), date(2023, 4, 25)],
            'profit': [20., 30., 999.], 'priority': [0, 2, 0],
        }).pipe(normalize_events)
        self.assertEqual(latest_events(frame, '2023-04-15')['profit'][0], 20)
        self.assertEqual(latest_events(frame, '2023-04-30')['profit'][0], 20)


if __name__ == '__main__':
    unittest.main()
