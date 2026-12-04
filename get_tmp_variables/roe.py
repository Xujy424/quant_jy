"""聚源 ROETTM：保留原始百分数单位，首次有效披露 PIT。"""
from pathlib import Path
import sys
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from get_tmp_variables.base.PIT import ReportSource, FundamentalConfig, update_fundamental

CONFIG = FundamentalConfig(
    name='roe_ttm',
    sources=(
        ReportSource('LC_MainIndexNew', 'ROETTM', priority=0),
        ReportSource('LC_STIBMainIndex', 'ROETTM',
                     where='AND f.IfMerged=1 AND f.IfAdjusted=2', priority=1),
    ),
    output_path='fundamental/profit/roe_ttm.bin',
)


def update_roe(root, connection, start=None, end=None):
    return update_fundamental(root, connection, CONFIG, start, end)


def main():
    from UpdateData.config import ROOT, get_jy_conn
    connection = get_jy_conn()
    try:
        path, stats = update_roe(ROOT, connection)
        print(path)
        for key, value in stats.items():
            print(f'{key}: {value}')
    finally:
        connection.close()
        get_jy_conn.cache_clear()


if __name__ == '__main__':
    main()