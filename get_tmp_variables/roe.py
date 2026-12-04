"""聚源 ROETTM：保留原始百分数单位，首次有效披露 PIT。"""
from pathlib import Path
import sys
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from get_tmp_variables.base.PIT import FundamentalConfig, update_fundamental




CONFIG = FundamentalConfig(
    name='roe_ttm',
    output_path='fundamental/profit/roe_ttm.bin',
)


# 字段查询由调用方提供；新增指标只需提供相同列名的 SQL。
SQL = """
SELECT f.ID AS id, m.SecuCode AS tick, f.EndDate AS end_date,
       f.InfoPublDate AS publish_date, f.ROETTM AS value, 0 AS source_priority
FROM dbo.LC_MainIndexNew AS f
JOIN dbo.SecuMain AS m ON m.CompanyCode = f.CompanyCode
WHERE m.SecuCategory = 1 AND m.SecuMarket IN (83, 90)
UNION ALL
SELECT f.ID AS id, m.SecuCode AS tick, f.EndDate AS end_date,
       f.InfoPublDate AS publish_date, f.ROETTM AS value, 1 AS source_priority
FROM dbo.LC_STIBMainIndex AS f
JOIN dbo.SecuMain AS m ON m.CompanyCode = f.CompanyCode
WHERE m.SecuCategory = 1 AND m.SecuMarket IN (83, 90)
  AND f.IfMerged = 1 AND f.IfAdjusted = 2
"""


def update_roe(root, connection, start=None, end=None):
    return update_fundamental(root, connection, CONFIG, SQL, start, end)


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
