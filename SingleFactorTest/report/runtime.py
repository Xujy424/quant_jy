"""单工作线程内的研究上下文；原始数据只加载一次，图表按参数缓存。"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import base64
import copy
import importlib
import io
import inspect
import json
import math
import os
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from scipy import stats

from ..base.factorbase import FactorBase
from ..base import maths as m
from ..base.create_base import FACTOR_NAME
from v2.UpdateData.config import ROOT
from .schema import CARDS, PORTFOLIO
from .input_aglin import FactorInputs

for font in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC"):
    if any(f.name == font for f in font_manager.fontManager.ttflist):
        matplotlib.rcParams["font.sans-serif"] = [font, "DejaVu Sans"]
        matplotlib.rcParams["axes.unicode_minus"] = False
        break


def key(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def remember(cache, identity, build, limit):
    if identity in cache:
        cache.move_to_end(identity)
        return cache[identity]
    value = build()  # 失败结果不进入缓存。
    cache[identity] = value
    while len(cache) > limit:
        cache.popitem(last=False)
    return value


def evaluate_kde(values, grid):
    """同一 KDE 独立网格点并行求值，不抽样、不近似密度。"""
    density = stats.gaussian_kde(values)
    if len(values) < 10000:
        return density(grid)
    workers = min(4, os.cpu_count() or 1)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return np.concatenate(list(pool.map(density, np.array_split(grid, workers))))


class PreparedBase(FactorBase):
    """保留原始算法，只缓存每个 horizon 的 IC 及公共 Barra 回归。"""
    def cal_target_holding(self, *args, **kwargs):
        bound = inspect.signature(FactorBase.cal_target_holding).bind(self, *args, **kwargs)
        bound.apply_defaults()
        identity = key({k: v for k, v in bound.arguments.items() if k != "self"})
        def build():
            super(PreparedBase, self).cal_target_holding(*args, **kwargs)
            names = ("target_holding", "long_target", "short_target", "benchmark_weight",
                     "active_target", "hedge_ratio", "realized_active_gross", "target_spec")
            return {name: getattr(self, name) for name in names}
        state = remember(self._target_cache, identity, build, 1)
        self.__dict__.update(state)
        return self.target_holding

    def cal_ics(self, horizons=(1, 3, 5, 10, 20)):
        self.cal_labels(horizons)
        for h in horizons:
            if h not in self._ic_cache:
                result = super().cal_ics((h,))
                self._ic_cache[h] = tuple(part[h] for part in result)
        self.ics = {h: self._ic_cache[h][0] for h in horizons}
        self.rankics = {h: self._ic_cache[h][1] for h in horizons}
        self.sign_ics = {h: self._ic_cache[h][2] for h in horizons}
        return self.ics, self.rankics, self.sign_ics

    def cal_barra_ret(self):
        if "barra" not in self._common:
            value = super().cal_barra_ret()
            self._common["barra"] = (value, {k: v for k, v in vars(self).items() if k.startswith("barra")})
        value, state = self._common["barra"]
        self.__dict__.update(state)
        return value


class ResearchRuntime:
    def __init__(self, root=None):
        self.root = Path(root or ROOT)
        self.raw = None
        self.prepared = OrderedDict()
        self.views = OrderedDict()
        self.outputs = OrderedDict()
        self.loads = 0
        self._domains = None
        self.inputs = FactorInputs(self.root)

    def factors(self):
        folder = self.root / "stock" / "factor_pool"
        if not folder.exists():
            folder = self.root / "factor_pool"
        return sorted(p.stem for p in folder.glob("*.bin"))

    def prepare(self, options):
        allowed = {"factor_name", "direction", "transform", "neutralize", "standardize"}
        if set(options) - allowed:
            raise ValueError("未知的基础参数")
        name = options.get("factor_name", FACTOR_NAME)
        if name not in self.inputs.items and name not in self.factors():
            raise ValueError("因子不在本地目录中")
        direction = options.get("direction", -1)
        if direction not in (-1, 1):
            raise ValueError("因子方向须为 ±1")
        if options.get("transform", "asinh") not in ("asinh", "none", "softsign", "piecewise", "rank_gaussian", "yeo_johnson"):
            raise ValueError("未知因子变换")
        if any(k in options and not isinstance(options[k], bool) for k in ("neutralize", "standardize")):
            raise ValueError("中性化和标准化须为布尔值")
        identity = key(options)

        def build():
            if self.raw is None:
                raw = PreparedBase(name, root=self.root)
                if name in self.inputs.items:
                    reader = raw._read_field
                    raw._read_field = lambda path: self.inputs.read(name, raw) if path == "factor_pool/" + name else reader(path)
                raw.load()
                raw.__dict__.pop("_read_field", None)
                raw._common = {}
                raw.cal_benchmark()
                self.raw = raw
                self.loads += 1
            base = copy.copy(self.raw)
            base.factor_name = name
            base.raw_alpha = self.inputs.read(name, base) if name in self.inputs.items else self.raw.raw_alpha if name == self.raw.factor_name else base._read_field("factor_pool/" + name)
            base.direction = direction
            base.transform = options.get("transform", "asinh")
            base.neutralize = options.get("neutralize", True)
            base.standardize = options.get("standardize", True)
            base._ic_cache = {}
            base._target_cache = OrderedDict()
            base.process_alpha()
            base.labels = getattr(self.raw, "labels", {})
            self.raw.labels = base.labels
            return base

        return identity, remember(self.prepared, identity, build, 1)

    def options(self, base):
        if self._domains is None:
            codes = base.fields["industry"].to_numpy()
            self._domains = dict(index=list(base.domain_masks["index"]),
                                 industry=sorted(str(int(x)) for x in np.unique(codes[np.isfinite(codes)])))
        return dict(**self._domains, years=[str(y) for y, mask in m.periods(base.dates).items() if str(y) != "Overall" and mask.any()], start=str(base.dates[0].date()),
                    end=str(base.dates[-1].date()), loads=self.loads)

    def parameters(self, card, supplied):
        controls = CARDS["basic"]["controls"] if card["group"] == "cross" else PORTFOLIO if card["group"] == "portfolio" else card["controls"]
        if set(supplied) - set(controls):
            raise ValueError("未知图表参数")
        params = {k: v["default"] for k, v in controls.items()}
        params.update(supplied)
        for name, spec in controls.items():
            value = params[name]
            if name not in ("name", "period") and "choices" in spec and value not in spec["choices"]:
                raise ValueError(f"{name} 选项无效")
            if "choices" not in spec:
                if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value < spec["min"]:
                    raise ValueError(f"{name} 数值无效")
                if spec["step"] == 1 and int(value) != value:
                    raise ValueError(f"{name} 须为整数")
                if spec["step"] == 1:
                    params[name] = int(value)
        if "num_groups" in params and "long_group" in params:
            n = params["num_groups"]
            if not 1 <= params["long_group"] <= n or not 1 <= params["short_group"] <= n:
                raise ValueError("组号超出分组数")
            params["group_numbers"] = (params.pop("long_group"), params.pop("short_group"))
        if params.get("domain") == "universe":
            params["name"] = None if card["group"] == "portfolio" else "equal"
        if params.get("max_participation", 0) > 1:
            raise ValueError("最大参与率不能大于 1")
        if "hedge_min_periods" in params and params["hedge_min_periods"] > params["hedge_window"]:
            raise ValueError("最少样本不能超过对冲窗口")
        return params

    def render(self, base_id, chart_id, supplied):
        if base_id not in self.prepared:
            raise ValueError("基础上下文已释放，请重新加载因子")
        card = CARDS[chart_id]
        params = self.parameters(card, supplied)
        base = self.prepared[base_id]
        if "period" in params and params["period"] not in ["Overall", *self.options(base)["years"]]:
            raise ValueError("请选择有效年份")
        domain = params.get("domain")
        if domain in ("industry", "index") and "name" in params:
            valid = self.options(base)[domain]
            if str(params["name"]) not in valid:
                raise ValueError("请选择当前分组域的有效名称")
        identity = key([base_id, chart_id, params])
        cached = identity in self.outputs
        started = time.monotonic()

        def build():
            view_id = key([base_id, card["group"] or card["module"], params])
            def make_view():
                view = copy.copy(base)
                # 原始大矩阵共享；函数会修改的派生状态在各视图内创建。
                view.labels = base.labels
                return view
            view = remember(self.views, view_id, make_view, 3)
            module = importlib.import_module("v2.SingleFactorTest.perform." + card["module"])
            function = getattr(module, card["function"])
            before = set(plt.get_fignums())
            try:
                if card["group"] == "cross":
                    if not hasattr(view, "_web_basic"):
                        view._web_basic = module.basic_info(view, **params)
                    value = function(view._web_basic, view.report_start)
                elif card["group"] == "portfolio":
                    if not hasattr(view, "portfolio"):
                        view.cal_portfolio(**params)
                    value = function(copy.copy(view), **params) if chart_id == "capacity" else function(view, view.portfolio)
                elif chart_id == "values":
                    plot_params = dict(params, period=None if params["period"] == "Overall" else params["period"])
                    value = function(view, **plot_params, kde_evaluator=evaluate_kde)
                else:
                    value = function(view, **params)
                if isinstance(value, pd.DataFrame):
                    values = value.astype(object).where(pd.notna(value), None)
                    formats = value.attrs.get("formats", {})
                    return dict(type="table", columns=[str(c) for c in value.columns],
                                formats=[formats.get(c) for c in value.columns],
                                index=[str(i) for i in value.index],
                                values=[[None if isinstance(x, (float, np.floating)) and not np.isfinite(x) else x.item() if isinstance(x, np.generic) else x for x in row] for row in values.to_numpy()])
                if isinstance(value, tuple):
                    value = next(item for item in value if isinstance(item, matplotlib.figure.Figure))
                buffer = io.BytesIO()
                value.savefig(buffer, format="png", dpi=120, bbox_inches="tight")
                return dict(type="image", src="data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode())
            finally:
                for number in set(plt.get_fignums()) - before:
                    plt.close(number)

        value = remember(self.outputs, identity, build, 48)
        return dict(result=value, cached=cached, seconds=round(time.monotonic()-started, 2))
