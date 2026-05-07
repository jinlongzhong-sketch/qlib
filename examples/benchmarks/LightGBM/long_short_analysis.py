"""
基于已经训好的 pred.pkl + label.pkl，计算多空中性策略表现。
不重训模型，直接用 SignalRecord 已落盘的 artifact。
"""

import sys
import pickle
import numpy as np
import pandas as pd
from pathlib import Path

MLRUNS = Path("/Users/intern/Desktop/qlib/examples/benchmarks/LightGBM/mlruns/891844169399489838")

RECORDERS = {
    "Alpha158_NASDAQ100":   "e2ee0d65643842f9b9988c1a39077678",
    "Alpha360_NASDAQ100":   "9d8e0425944c42e5b00d0d887e024764",
    "Alpha360_SP500_soft":  "7258df0d54d34d18a91f2ab492b2065a",
    "Alpha158_CSI300_A":    "def108bf01a744c8859f9758ba61e5c0",
}

ANN_SCALER = 252


def calc_long_short(pred: pd.Series, label: pd.Series, quantile: float):
    df = pd.DataFrame({"pred": pred, "label": label}).dropna()
    g = df.groupby(level="datetime", group_keys=False)

    def topk(x, q, largest=True):
        n = max(int(len(x) * q), 1)
        return x.nlargest(n, columns="pred") if largest else x.nsmallest(n, columns="pred")

    long_r  = g.apply(lambda x: topk(x, quantile, True ).label.mean())
    short_r = g.apply(lambda x: topk(x, quantile, False).label.mean())
    avg_r   = g.label.mean()
    ls_r    = (long_r - short_r) / 2
    long_excess  = long_r  - avg_r
    short_excess = short_r - avg_r
    return long_r, short_r, avg_r, ls_r, long_excess, short_excess


def stats(r: pd.Series, name: str):
    r = r.dropna()
    mean = r.mean()
    std  = r.std()
    ann_ret = mean * ANN_SCALER
    ann_sharpe = (mean / std) * np.sqrt(ANN_SCALER) if std > 0 else np.nan
    cum = (1 + r).cumprod()
    mdd = (cum / cum.cummax() - 1).min()
    win = (r > 0).mean()
    return {
        "name": name,
        "ann_return": ann_ret,
        "ann_sharpe": ann_sharpe,
        "max_drawdown": mdd,
        "win_rate": win,
        "n_days": len(r),
    }


def fmt(s):
    return (
        f"  {s['name']:30s} | "
        f"ann_ret={s['ann_return']:+.4f} | "
        f"sharpe={s['ann_sharpe']:+.3f} | "
        f"mdd={s['max_drawdown']:+.4f} | "
        f"win={s['win_rate']:.3f} | "
        f"n={s['n_days']}"
    )


def main():
    quantile = 0.2

    for tag, rid in RECORDERS.items():
        art = MLRUNS / rid / "artifacts"
        pred_path  = art / "pred.pkl"
        label_path = art / "label.pkl"
        if not pred_path.exists() or not label_path.exists():
            print(f"[skip] {tag}: missing pred/label")
            continue

        pred  = pd.read_pickle(pred_path)
        label = pd.read_pickle(label_path)

        if isinstance(pred, pd.DataFrame):
            pred = pred.iloc[:, 0]
        if isinstance(label, pd.DataFrame):
            label = label.iloc[:, 0]

        long_r, short_r, avg_r, ls_r, long_excess, short_excess = calc_long_short(pred, label, quantile)

        print(f"\n========== {tag}  (quantile={quantile}) ==========")
        print(f"  test 期间: {ls_r.index.min().date()} ~ {ls_r.index.max().date()}")
        print(fmt(stats(ls_r,        "Long-Short (中性, 不计成本)")))
        print(fmt(stats(long_excess, "Long  - Avg (纯多头超额)")))
        print(fmt(stats(short_excess,"Short - Avg (空头侧 alpha)")))
        print(fmt(stats(long_r,      "Long  绝对收益(等权)")))
        print(fmt(stats(short_r,     "Short 绝对收益(等权)")))
        print(fmt(stats(avg_r,       "市场均值(全持仓基准)")))


if __name__ == "__main__":
    main()
