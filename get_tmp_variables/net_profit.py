"""Juyuan cumulative parent net profit, using the shared first-disclosure PIT path."""
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from get_tmp_variables.base.PIT import FundamentalConfig, update_fundamental


CONFIG = FundamentalConfig(
    name="net_profit",
    output_path="fundamental/profit/net_profit.bin",
    events_path="fundamental/profit/events.parquet",
)

SQL = """
SELECT f.ID AS id, s.SecuCode AS tick, f.EndDate AS end_date,
       f.InfoPublDate AS publish_date, f.NPParentCompanyOwners AS value,
       2 AS source_priority
FROM dbo.LC_IncomeStatementAll AS f
JOIN dbo.SecuMain AS s ON f.CompanyCode = s.CompanyCode
WHERE f.IfMerged = 1 AND f.IfAdjusted = 2 AND f.IfComplete = 1
  AND f.BulletinType IN (20, 30)
  AND s.SecuCategory = 1 AND s.SecuMarket IN (83, 90)
UNION ALL
SELECT f.ID, s.SecuCode, f.EndDate, f.InfoPublDate,
       f.NPParentCompanyOwners, 2
FROM dbo.LC_STIBIncomeState AS f
JOIN dbo.SecuMain AS s ON f.CompanyCode = s.CompanyCode
WHERE f.IfMerged = 1 AND f.IfAdjusted = 2 AND f.IfComplete = 1
  AND s.SecuCategory = 1 AND s.SecuMarket IN (83, 90)
UNION ALL
SELECT f.ID, s.SecuCode, f.EndDate, f.InfoPublDate,
       f.NPParentCompanyOwners, 1
FROM dbo.LC_PerformanceLetters AS f
JOIN dbo.SecuMain AS s ON f.CompanyCode = s.CompanyCode
WHERE s.SecuCategory = 1 AND s.SecuMarket IN (83, 90)
UNION ALL
SELECT f.ID, s.SecuCode, f.EndDate, f.InfoPublDate,
       (f.EProfitFloor + f.EProfitCeiling) / 2.0, 0
FROM dbo.DZ_PerformanceForecast AS f
JOIN dbo.SecuMain AS s ON f.CompanyCode = s.CompanyCode
WHERE f.ForecastObject = 10
  AND s.SecuCategory = 1 AND s.SecuMarket IN (83, 90)
"""


def update_net_profit(root, connection, start=None, end=None):
    return update_fundamental(root, connection, CONFIG, SQL, start, end)


def main():
    from UpdateData.config import ROOT, get_jy_conn
    connection = get_jy_conn()
    try:
        path, stats = update_net_profit(ROOT, connection)
        print(path)
        for key, value in stats.items():
            print(f"{key}: {value}")
    finally:
        connection.close()
        get_jy_conn.cache_clear()


if __name__ == "__main__":
    main()
