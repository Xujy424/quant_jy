import pandas as pd

style_pool = pd.read_excel(
    r"C:\Users\xujiayi\Desktop\证券池导出模板-科创.xlsx",
    sheet_name="现风格池",
)[['股票代码','股票名称']].drop_duplicates()

new_entry = pd.read_excel(
    r"C:\Users\xujiayi\Desktop\证券池导出模板-科创.xlsx",
    sheet_name="新入",
)[['股票代码','股票名称']].drop_duplicates()


universe = pd.read_excel(
    r"C:\Users\xujiayi\Desktop\证券池导出模板-科创.xlsx",
    sheet_name="全A-ST-BJ",
)

print(len(style_pool), len(new_entry), len(universe))

overlap_set = set(style_pool['股票代码'].tolist()) & set(new_entry['股票代码'].tolist())
new = new_entry[~new_entry['股票代码'].isin(overlap_set)]
new.to_excel(r"C:\Users\xujiayi\Desktop\科创风格池新入20261218.xlsx", sheet_name="新入", index=False)



new_style_pool = pd.concat([style_pool, new], ignore_index=True)
new_style_pool = new_style_pool[
    ~new_style_pool['股票名称'].astype(str).str.contains('ST', na=False)
].copy()
# 风格池需剔除*ST晶华


product_pool = universe[~universe['股票代码'].isin(new_style_pool['股票代码'].tolist())]
print(product_pool)
print(len(style_pool),len(universe), len(new_style_pool), len(product_pool))
product_pool.to_excel(r"C:\Users\xujiayi\Desktop\科创投资池新入20261218.xlsx", sheet_name="投资池新入", index=False)


