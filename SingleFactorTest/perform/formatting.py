"""表格展示格式；保留数值，避免格式化影响后续计算。"""


def format_table(frame, percent=(), decimals=None):
    frame.attrs["formats"] = {
        column: "percent2" if column in percent else f"fixed{decimals}" if decimals is not None else None
        for column in frame.columns
    }
    return frame


PERFORMANCE_PERCENT = ("annual_return", "annual_vol", "max_drawdown", "turnover")
