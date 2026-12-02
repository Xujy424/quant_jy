"""用原始函数验证缓存、跨图表隔离和 HTTP 登录；不依赖网络盘。"""
import copy
from collections import OrderedDict
import json
import threading
import unittest
from unittest.mock import patch
from urllib.request import Request, build_opener, HTTPCookieProcessor
from urllib.error import HTTPError

import numpy as np
import pandas as pd

from .runtime import PreparedBase, ResearchRuntime, key
from .schema import CARDS
from ..base.factorbase import BARRA_FIELDS


def sample():
    rng = np.random.default_rng(42)
    b = PreparedBase("sample", neutralize=False, direction=1)
    b.dates = pd.date_range("2023-01-01", periods=160, freq="B")
    b.ticks = pd.Index([str(i) for i in range(40)])
    def frame(x):
        return pd.DataFrame(x, index=b.dates, columns=b.ticks)
    b.raw_alpha = frame(rng.normal(size=(160, 40)))
    b.pct = frame(rng.normal(0, .01, (160, 40)))
    close = (1+b.pct).cumprod()*20
    b.fields = dict(close=close, vwap=close*.999, open=close, pct=b.pct*100,
                    market_cap=frame(np.ones((160, 40))*1e8),
                    tradable=frame(np.ones((160, 40))), tradable_t=frame(np.ones((160, 40))),
                    adjustment=frame(np.ones((160, 40))), st=frame(np.zeros((160, 40))),
                    amount=frame(np.ones((160, 40))*1e9),
                    industry=frame(np.tile(np.arange(40)%2, (160, 1))),
                    barra={name: frame(rng.normal(size=(160, 40))) for name in BARRA_FIELDS})
    b._common = {}
    b._ic_cache = {}
    b._target_cache = OrderedDict()
    b.process_alpha()
    b.labels = {}
    b.report_start = b.dates[0]
    b.domain_masks = dict(universe=b.fields['tradable_t'].eq(1), industry=b.fields['industry'],
                          index={'sample_index': b.fields['tradable_t'].eq(1)})
    weight = frame(np.ones((160, 40))/40)
    b.domain_weights = dict(universe=weight, index={'sample_index': weight},
                           industry={str(i): weight.where(b.fields['industry'].eq(i), 0)*2 for i in [0, 1]})
    b.cal_benchmark()
    return b


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.runtime = ResearchRuntime()
        self.base = sample()
        self.runtime.prepared['sample'] = self.base

    def test_all_original_functions(self):
        for name in CARDS:
            with self.subTest(card=name):
                result = self.runtime.render('sample', name, {})
                self.assertIn(result['result']['type'], ('table', 'image'))
                self.assertTrue(self.runtime.render('sample', name, {})['cached'])

    def test_portfolio_shared_and_capacity_does_not_mutate_it(self):
        self.runtime.render('sample', 'nav', {})
        view = next(iter(self.runtime.views.values()))
        original = view.portfolio
        self.runtime.render('sample', 'pnl', {})
        self.runtime.render('sample', 'capacity', {})
        self.assertIs(view.portfolio, original)

    def test_ic_horizons_and_shared_labels(self):
        self.runtime.render('sample', 'ic_table', {'horizon': 1})
        self.runtime.render('sample', 'ic_table', {'horizon': 5})
        self.assertEqual(set(self.base._ic_cache), {1, 5})
        self.assertTrue({1, 5}.issubset(self.base.labels))

    def test_raw_loading_only_once(self):
        def load(base):
            base.__dict__.update(copy.copy(self.base.__dict__))
            return base
        with patch.object(self.runtime, 'factors', return_value=['sample']), patch.object(PreparedBase, 'load', load):
            options = dict(factor_name='sample', neutralize=False)
            self.runtime.prepare(options)
            self.runtime.prepare(options)
            self.runtime.prepare(dict(options, transform='none'))
        self.assertEqual(self.runtime.loads, 1)

    def test_validation(self):
        with self.assertRaises(ValueError):
            self.runtime.render('sample', 'nav', {'lot_size': 0})
        with self.assertRaises(ValueError):
            self.runtime.render('sample', 'basic', {'num_groups': 2, 'long_group': 10})

    def test_parallel_kde_matches_original(self):
        from scipy.stats import gaussian_kde
        from .runtime import evaluate_kde
        values = np.random.default_rng(8).normal(size=30000)
        grid = np.linspace(-5, 5, 80)
        np.testing.assert_array_equal(evaluate_kde(values, grid), gaussian_kde(values)(grid))

    def test_table_formats_and_year_selection(self):
        percent = {'annual_return', 'annual_vol', 'max_drawdown', 'turnover'}
        for chart in ['yearly', 'group_table', 'domains']:
            result = self.runtime.render('sample', chart, {})['result']
            for column, fmt in zip(result['columns'], result['formats']):
                if column in percent:
                    self.assertEqual(fmt, 'percent2')
                elif chart != 'yearly':
                    self.assertEqual(fmt, 'fixed3')
            self.assertTrue(result['index'])
        monthly = self.runtime.render('sample', 'monthly', {})['result']
        self.assertEqual(monthly['columns'], [f'{i}M' for i in range(1, 13)])
        self.assertEqual(set(monthly['formats']), {'percent2'})
        values = self.runtime.render('sample', 'values_table', {})['result']
        self.assertEqual(set(values['formats']), {'fixed3'})
        self.assertEqual(self.runtime.options(self.base)['years'], ['2023'])
        image = self.runtime.render('sample', 'values', {'period': '2023'})['result']
        self.assertEqual(image['type'], 'image')
        with self.assertRaises(ValueError):
            self.runtime.render('sample', 'values', {'period': '1900'})

    def test_fee_changes_reuse_targets(self):
        self.runtime.render('sample', 'nav', {'commission': .001})
        with patch('v2.SingleFactorTest.base.factorbase.FactorBase.cal_groups', side_effect=AssertionError('unexpected rebuild')):
            self.runtime.render('sample', 'nav', {'commission': .003})

    def test_uploaded_factor_preview_and_binary_round_trip(self):
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from .input_aglin import FactorInputs
        from v2.GetData.data_pool import AxisLoader, DataPool
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'axis').mkdir()
            (root/'stock').mkdir()
            np.save(root/'axis/dates.npy', np.append(self.base.dates.to_numpy(dtype='datetime64[D]'), np.datetime64('NaT')))
            np.save(root/'axis/stock_ticks.npy', np.array([*self.base.ticks, '']))
            runtime = ResearchRuntime(root)
            runtime.raw = self.base
            self.base.data = SimpleNamespace(axis=AxisLoader(root, 'stock'))
            uploaded = runtime.inputs.upload('custom.csv', 'date,1,0\n2023-01-02,1,2\n')
            try:
                path = root/'stock/factor_pool/custom.bin'
                self.assertFalse(path.exists())
                _, prepared = runtime.prepare(dict(factor_name=uploaded['factor_name'], direction=1, transform='none', neutralize=False, standardize=False))
                np.testing.assert_array_equal(prepared.raw_alpha.iloc[0, :2], [2, 1])
                self.assertTrue(prepared.raw_alpha.iloc[1:].isna().all().all())
                runtime.inputs.save(uploaded['factor_name'])
                with DataPool(root, asset='stock') as pool:
                    np.testing.assert_array_equal(pool.read('factor_pool/custom', '2023-01-02')[:2], [2, 1])
                self.assertEqual(path.stat().st_size, 161*41*4)
                with self.assertRaises(ValueError):
                    runtime.inputs.save(uploaded['factor_name'])
                with self.assertRaises(ValueError):
                    runtime.inputs.upload('duplicate.csv', 'date,1,000001\n2023-01-02,1,2\n')
            finally:
                runtime.inputs.temp.cleanup()

    def test_http_auth(self):
        from .web import create_server
        with patch.object(self.runtime, 'factors', return_value=['sample']):
            server = create_server(port=0, password='测试密码-test', runtime=self.runtime)
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            root = 'http://127.0.0.1:' + str(server.server_port)
            client = build_opener(HTTPCookieProcessor())
            try:
                with self.assertRaises(HTTPError):
                    client.open(root+'/api/config')
                client.open(Request(root+'/api/login', data=json.dumps({'password':'测试密码-test'}).encode(), headers={'Content-Type':'application/json'})).close()
                self.assertEqual(json.load(client.open(root+'/api/config'))['factors'], ['sample'])
                page = client.open(root+'/xujiayi/SingleFactorTest').read().decode('utf-8')
                self.assertIn('xujiayi SingleFactorTest', page)
            finally:
                server.shutdown()
                server.server_close()
                server.service.pool.shutdown()

    def test_https_requires_certificate_pair(self):
        from .web import create_server
        with self.assertRaises(ValueError):
            create_server(port=0, certfile='missing.pem')

    def test_queue_deduplicates_and_cancels_obsolete_requests(self):
        from .web import ResearchService
        entered, release = threading.Event(), threading.Event()
        calls = []
        class BlockingRuntime:
            def render(self, base_id, chart_id, params):
                calls.append(chart_id)
                if chart_id == 'block':
                    entered.set()
                    release.wait(5)
                return {}
        service = ResearchService(runtime=BlockingRuntime())
        try:
            service.submit('chart', dict(client_id='tab', base_id='x', chart_id='block'))
            self.assertTrue(entered.wait(2))
            data = dict(client_id='tab', base_id='x', chart_id='basic', params={'v': 1})
            old = service.submit('chart', data)
            self.assertEqual(service.submit('chart', data), old)
            new = service.submit('chart', dict(data, params={'v': 2}))
            self.assertEqual(service.snapshot(old)['status'], 'cancelled')
            service.cancel('tab')
            self.assertEqual(service.snapshot(new)['status'], 'cancelled')
        finally:
            release.set()
            service.pool.shutdown()
        self.assertEqual(calls, ['block'])


if __name__ == '__main__':
    unittest.main()
