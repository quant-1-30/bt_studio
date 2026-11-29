#! /usr/bin/env python3

from __future__ import annotations

import argparse
import glob
import os

import polars as pl

from bt_studio.constant import FEATURE_DIR
from bt_studio.default_config import PRODUCTION_COMMON_PARAMS
from bt_studio.pipeline.preprocess.panel import build_static_panel
from bt_studio.utils.months import align_date_col

ENTRY_BARS = [("10:00", 30), ("11:30", 119), ("13:30", 150), ("14:50", 230)]


def _discover_dret(month: str) -> str:
    ym_start = int(month) * 100 + 1
    ym_end = int(month) * 100 + 31
    for h in sorted(glob.glob("result/cache/evals/static/*/dret.parquet")):
        try:
            rng = pl.scan_parquet(h).select(pl.col("day").min().alias("mn"), pl.col("day").max().alias("mx")).collect()
            mn, mx = rng["mn"][0], rng["mx"][0]
            if mn is not None and mx is not None and int(mn) <= ym_end and int(mx) >= ym_start:
                return h
        except Exception:
            continue
    hits = sorted(glob.glob("result/cache/evals/static/*/dret.parquet"))
    if hits:
        return hits[0]
    alt = "result/artifacts/tune/global_daily.parquet"
    return alt if os.path.exists(alt) else ""


def main() -> None:
    p = argparse.ArgumentParser(description="成本闸门: 多时点×多周期扫描")
    p.add_argument("--month", default="201004")
    p.add_argument("--cost", type=float, default=0.002)
    p.add_argument("--dret", default="")
    args = p.parse_args()

    dret = args.dret or _discover_dret(args.month)
    if not dret:
        raise SystemExit("未找到 dret.parquet, 用 --dret 指定")

    cc = dict(PRODUCTION_COMMON_PARAMS)
    cc["max_workers"] = os.cpu_count() or 1
    fp = "5d060a56bbf0"  # 任意特征的面板仅用于取 OHLCV anchors; 信号用原始日内收益
    feat = f"f_{fp}"
    feat_lf = align_date_col(pl.scan_parquet(os.path.join(FEATURE_DIR, fp, f"hf_{feat}_{args.month}.parquet")))

    agg_exprs = [pl.col("open").filter(pl.col("bar_idx") == 0).first().alias("open")]
    for _, b in ENTRY_BARS:
        agg_exprs.append(pl.col("close").filter(pl.col("bar_idx") == b).first().alias(f"c{b}"))
    anchors = (
        feat_lf.group_by(["day", "sid"]).agg(agg_exprs)
        .sort(["sid", "day"])
        .with_columns([
            pl.col("c230").shift(-1).over("sid").alias("t1_close"),
            pl.col("c230").shift(-2).over("sid").alias("t2_close"),
        ])
        .collect(engine="streaming")
    )

    static_df = build_static_panel(feat_lf, pl.scan_parquet(dret), dict(cc, feature_col=feat), is_train=True).collect(engine="streaming")
    df = anchors.join(static_df, on=["day", "sid"], how="inner")

    df = df.with_columns([
        pl.col("c230").truediv(pl.col("c30")).sub(1.0).alias("fwd_intra_10"),
        pl.col("c230").truediv(pl.col("c119")).sub(1.0).alias("fwd_intra_1130"),
        pl.col("c230").truediv(pl.col("c150")).sub(1.0).alias("fwd_intra_1330"),
        pl.col("t1_close").truediv(pl.col("c230")).sub(1.0).alias("fwd_t1close"),
        pl.col("t2_close").truediv(pl.col("c230")).sub(1.0).alias("fwd_t2close"),
        (pl.col("c230").mul(1.0 + pl.col("raw_exit_5m"))).truediv(pl.col("c30")).sub(1.0).alias("fwd_t1_10"),
        (pl.col("c230").mul(1.0 + pl.col("raw_exit_5m"))).truediv(pl.col("c119")).sub(1.0).alias("fwd_t1_1130"),
        (pl.col("c230").mul(1.0 + pl.col("raw_exit_5m"))).truediv(pl.col("c150")).sub(1.0).alias("fwd_t1_1330"),
        pl.col("c30").truediv(pl.col("open")).sub(1.0).alias("sig_10"),
        pl.col("c119").truediv(pl.col("open")).sub(1.0).alias("sig_1130"),
        pl.col("c150").truediv(pl.col("open")).sub(1.0).alias("sig_1330"),
        pl.col("c230").truediv(pl.col("open")).sub(1.0).alias("sig_1450"),
    ])

    def bottom10_net(sig_col, fwd_col, label, legal):
        d = df.drop_nulls([sig_col, fwd_col])
        if d.height < 100:
            return
        thr = d[sig_col].quantile(0.10)
        gross = float(d.filter(pl.col(sig_col) <= thr)[fwd_col].median())
        full = float(d[fwd_col].median())
        net = gross - args.cost
        flag = "✅" if (net > 0 and legal) else "❌"
        tag = "合法" if legal else "T+1不合法"
        print(f"{label:<34} 全样本{full*1e4:>7.1f}b 底10%毛{gross*1e4:>7.1f}b 净{net*1e4:>7.1f}b {flag} ({tag})")

    print(f"月份 {args.month}, 样本 {df.height}, 成本 {args.cost*1e4:.0f}bps, 信号=买跌(入场前日内收益)\n")
    bottom10_net("sig_10", "fwd_intra_10", "10:00 → 收盘 (日内)", legal=False)
    bottom10_net("sig_1130", "fwd_intra_1130", "11:30 → 收盘 (日内)", legal=False)
    bottom10_net("sig_1330", "fwd_intra_1330", "13:30 → 收盘 (日内)", legal=False)
    bottom10_net("sig_10", "fwd_t1_10", "10:00 → T+1 开盘+5m", legal=True)
    bottom10_net("sig_1130", "fwd_t1_1130", "11:30 → T+1 开盘+5m", legal=True)
    bottom10_net("sig_1330", "fwd_t1_1330", "13:30 → T+1 开盘+5m", legal=True)
    for name, col in [("5m", "raw_exit_5m"), ("15m", "raw_exit_15m"), ("30m", "raw_exit_30m")]:
        bottom10_net("sig_1450", col, f"14:50 → T+1 开盘+{name}", legal=True)
    bottom10_net("sig_1450", "fwd_t1close", "14:50 → T+1 收盘", legal=True)
    bottom10_net("sig_1450", "fwd_t2close", "14:50 → T+2 收盘", legal=True)


if __name__ == "__main__":
    main()
