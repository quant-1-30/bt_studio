#! /usr/bin/env python3

from __future__ import annotations

import argparse
import glob
import os

import polars as pl

from bt_studio.constant import FEATURE_DIR
from bt_studio.default_config import PRODUCTION_COMMON_PARAMS
from bt_studio.pipeline.preprocess.panel import build_static_panel
from bt_studio.utils.math_func import entry_bar_idx
from bt_studio.utils.months import align_date_col


def _discover_dret(month: str) -> str:
    """自动发现覆盖指定月份的 daily dret (选 day 范围覆盖该月的那个, 而非首个)。"""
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
    p = argparse.ArgumentParser(description="成本闸门: 反转多头腿 + 带成本回测")
    p.add_argument("--month", default="201004", help="特征月份 YYYYMM")
    p.add_argument("--cost", type=float, default=0.002, help="round-trip 成本 (小数, 默认 0.002=20bps)")
    p.add_argument("--dret", default="", help="daily dret parquet 路径 (默认自动发现)")
    p.add_argument("--fp", default="5d060a56bbf0", help="负IC特征指纹 (默认 5d060a56bbf0)")
    args = p.parse_args()

    dret = args.dret or _discover_dret(args.month)
    if not dret:
        raise SystemExit("未找到 dret.parquet, 用 --dret 指定")

    cc = dict(PRODUCTION_COMMON_PARAMS)
    cc["max_workers"] = os.cpu_count() or 1
    entry = entry_bar_idx(cc)
    fp = args.fp
    feat = f"f_{fp}"
    feat_path = os.path.join(FEATURE_DIR, fp, f"hf_{feat}_{args.month}.parquet")
    if not os.path.exists(feat_path):
        raise SystemExit(f"特征不存在: {feat_path}")

    feat_lf = align_date_col(pl.scan_parquet(feat_path))
    static_df = build_static_panel(feat_lf, pl.scan_parquet(dret), dict(cc, feature_col=feat), is_train=True).collect(engine="streaming")

    feat_entry = (
        feat_lf.filter(pl.col("bar_idx") == entry)
        .select(["day", "sid", pl.col(feat).alias("feat_val"), "close", "open"])
        .collect(engine="streaming")
    )
    df = feat_entry.join(static_df, on=["day", "sid"], how="inner").drop_nulls(["feat_val", "raw_exit_5m"])
    df = df.with_columns((pl.col("close") / pl.col("open") - 1.0).alias("day_ret"))

    print(f"月份 {args.month}, 样本 {df.height}, 成本 {args.cost*1e4:.0f}bps round-trip\n")
    print(f"{'信号':<18} {'窗口':<12} {'全样本':>8} {'底10%毛':>8} {'底10%净':>8}")
    for sig_name, sig_col in [("日内收益(买跌)", "day_ret"), (f"特征{fp[:8]}(买低)", "feat_val")]:
        for t in ("raw_exit_5m", "raw_exit_15m", "raw_exit_30m"):
            d = df.drop_nulls([sig_col, t])
            if d.height < 100:
                continue
            thr = d[sig_col].quantile(0.10)
            gross = float(d.filter(pl.col(sig_col) <= thr)[t].median())
            full = float(d[t].median())
            net = gross - args.cost
            flag = "✅" if net > 0 else "❌"
            print(f"{sig_name:<18} {t.replace('raw_','exit_'):<12} {full*1e4:>7.1f}b {gross*1e4:>7.1f}b {net*1e4:>7.1f}b {flag}")

    print("\n=== 判据 ===")
    print(f"「买低值组」净收益须 > 0 才有可交易 alpha; 普遍 ❌ 则该时点在 {args.cost*1e4:.0f}bps 成本下 NO-GO")


if __name__ == "__main__":
    main()
