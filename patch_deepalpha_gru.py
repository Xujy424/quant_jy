"""DeepAlpha_v3 GRU 增量补丁：在项目根目录执行，保留 Transformer 默认行为。"""
import argparse
import ast
import re
from pathlib import Path


GRU = '''class GRUTemporalEncoder(nn.Module):
    """价量时序 GRU；忽略无效时间步，完全缺失历史输出零向量。"""
    def __init__(self, dim, lookback, cfg):
        super().__init__()
        d = cfg.hidden
        self.proj = nn.Linear(dim, d)
        self.encoder = nn.GRU(d, d, num_layers=cfg.layers, batch_first=True,
                              dropout=cfg.dropout if cfg.layers > 1 else 0.)
        self.norm = nn.LayerNorm(d)

    def forward(self, x, padding):
        # 稳定排序将有效时间步前移，保留有效观测的时间顺序。
        # 使用稠密 GRU + 最后有效状态，避免 pack 所需的 CPU 长度同步。
        valid = ~padding
        lengths = valid.sum(dim=1)
        order = padding.to(torch.int32).argsort(dim=1, stable=True)
        h = self.proj(x.masked_fill(padding.unsqueeze(-1), 0.))
        h = h.gather(1, order.unsqueeze(-1).expand(-1, -1, h.size(-1)))
        h, _ = self.encoder(h)
        idx = (lengths - 1).clamp_min(0)
        out = h[torch.arange(h.size(0), device=h.device), idx]
        return self.norm(out).masked_fill(lengths.eq(0).unsqueeze(-1), 0.)


'''


def once(text, pattern, replacement, name):
    result, n = re.subn(pattern, replacement, text, flags=re.M)
    if n != 1:
        raise ValueError(f'{name}: 预期匹配一次，实际 {n} 次；未写入任何修改。')
    return result


def patch(root):
    root = Path(root)
    paths = [root/'config.py', root/'main.py', root/'models'/'backbone.py']
    config, main, backbone = [p.read_text(encoding='utf-8') for p in paths]
    markers = [bool(re.search(r'^\s+temporal\s*:\s*str\s*=', config, re.M)),
               '--temporal' in main, 'class GRUTemporalEncoder' in backbone]
    if all(markers):
        print('GRU 补丁已经存在；没有修改文件。')
        return
    if any(markers):
        raise ValueError('检测到部分 GRU 补丁或已有同名接口，请先检查 git diff。')
    config_new = once(config, r'^(class ModelConfig[^\n]*:\s*\n)',
                      r'\1    temporal: str = "transformer"\n', 'config.py ModelConfig')
    main_new = once(main, r'^(\s*)p\.add_argument\([\'\"]--model[\'\"][^\n]*\)\s*$',
                    lambda m: m.group(0).rstrip()+'\n'+m.group(1).split('\n')[-1]+
                    'p.add_argument("--temporal", choices=("transformer", "gru"), default="transformer")',
                    'main.py --model')
    main_new = once(main_new, r'^(?P<indent>[ \t]*)(?P<line>[^\n]*\bc\s*=\s*Config\(\)[ \t]*)$',
                    lambda m: m.group(0)+'\n'+m.group('indent')+'c.model.temporal = a.temporal',
                    'main.py Config')
    backbone_new = once(backbone, r'^class Backbone\(nn\.Module\):',
                        lambda m: GRU+m.group(0), 'backbone.py Backbone')
    backbone_new = once(backbone_new,
                        r'^(?P<i>[ \t]+)self\.temporal\s*=\s*TemporalEncoder\(pv_dim,\s*lookback,\s*cfg\)[ \t]*$',
                        lambda m: m.group('i')+'encoder = {"transformer": TemporalEncoder, "gru": GRUTemporalEncoder}[getattr(cfg, "temporal", "transformer")]\n'+m.group('i')+'self.temporal = encoder(pv_dim, lookback, cfg)',
                        'backbone.py self.temporal')
    # 先验证全部源文件语法，再写入；保留其余逻辑与参数。
    updates = [config_new, main_new, backbone_new]
    for path, source in zip(paths, updates):
        ast.parse(source, filename=str(path))
    for path, source in zip(paths, updates):
        path.write_text(source, encoding='utf-8')
        print(f'PATCHED: {path}')
    print('完成。默认仍为 transformer；--temporal gru 启用 GRU。')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('Models/DeepAlpha_v3'))
    a = p.parse_args()
    patch(a.root)
