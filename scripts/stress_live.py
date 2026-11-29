#! /usr/bin/env python3

from __future__ import annotations

import argparse
import asyncio
import datetime
import os
import random
import shutil
import subprocess
import time
from typing import Optional

import polars as pl

from bt_studio.plugins.zmq_client import ZmqClient
from bt_studio.plugins.xtp import QuoteSubscribeError, TopkQuoteCache
from bt_studio.trade import snapshot_to_bars

UNIVERSE = "/Users/hengxinliu/startup/bt_studio/result/artifacts/tune/global_daily.parquet"
SNAPSHOT_EVERY_S = 600.0   
LOG_EVERY_S = 60.0    
_POLL_S = 5.0              

_LOOKBACK_YM = 100         
_BARS_PER_DAY = 240        
_MAX_PER_EXCHANGE = 100    # test account 


def sample_universe(n: int, seed: int = 42) -> list[str]:
    lf = pl.scan_parquet(UNIVERSE)
    max_ym = lf.select((pl.col("day") // 100).max()).collect().item()
    sids = sorted(
        s.decode() if isinstance(s, bytes) else str(s)
        for s in lf.filter(pl.col("day") // 100 >= max_ym - _LOOKBACK_YM).select(pl.col("sid").unique()).collect()["sid"].to_list()
    )
    sids = [t for t in sids if not t.startswith(("43", "83", "87", "88", "92"))]
    sh = [t for t in sids if t.startswith(("6", "5", "9"))]
    sz = [t for t in sids if not t.startswith(("6", "5", "9"))]
    rng = random.Random(seed)
    per = min(n // 2, _MAX_PER_EXCHANGE)  
    return rng.sample(sh, min(per, len(sh))) + rng.sample(sz, min(per, len(sz)))


async def run(endpoint: str, tickers: list[str], minutes: int, out_dir: str) -> int:
    os.makedirs(out_dir, exist_ok=True)
    client = ZmqClient(endpoint, timeout=30.0, rcvhwm=65536)
    cache = TopkQuoteCache(client, tickers, hfq_scales={})
    # on_clock time.time / time.monotonic stop when suspend
    start = time.time()
    deadline = start + minutes * 60.0
    next_log = next_snap = start
    try:
        await client.connect()
        ack = None
        try:
            ack = await cache.start()
        except QuoteSubscribeError as e:
            by_reason: dict[str, int] = {}
            for err_id, msg in e.failures.values():
                by_reason[f"{err_id} {msg}"] = by_reason.get(f"{err_id} {msg}", 0) + 1
            print(f"[stress] ⚠ {e}\n[stress] 被拒原因分布: {by_reason}", flush=True)
        print(f"[stress] 订阅 {len(tickers)} 只: ack={ack}", flush=True)

        while time.time() < deadline:
            await asyncio.sleep(_POLL_S)
            now = time.time()
            if now >= next_log:
                el = now - start
                n_live = len(cache.snapshot_bars(up_to_bar_idx=_BARS_PER_DAY - 1)["sid"]) // _BARS_PER_DAY
                print(
                    f"[stress] +{el/60:.0f}min  ticks={cache.ticks_ingested} "
                    f"frames={cache.frames_received}  live={n_live}",
                    flush=True,
                )
                next_log = now + LOG_EVERY_S
            if now >= next_snap:
                snap = cache.snapshot_bars(up_to_bar_idx=_BARS_PER_DAY - 1)
                if snap["sid"]:
                    bars = snapshot_to_bars(snap, datetime.date.today())
                    path = os.path.join(out_dir, f"snap_{datetime.datetime.now().strftime('%H%M%S')}.parquet")
                    bars.write_parquet(path)
                    print(f"[stress] snapshot {path}: {bars.height} row", flush=True)
                else:
                    print("[stress] skip", flush=True)
                next_snap = now + SNAPSHOT_EVERY_S

        snap = cache.snapshot_bars(up_to_bar_idx=_BARS_PER_DAY - 1)
        if snap["sid"]:
            bars = snapshot_to_bars(snap, datetime.date.today())
            path = os.path.join(out_dir, f"snap_final_{datetime.datetime.now().strftime('%H%M%S')}.parquet")
            bars.write_parquet(path)
            print(f"[stress] final {path}: {bars.height} row", flush=True)
        print(f"[stress] finished: ticks={cache.ticks_ingested} frames={cache.frames_received}", flush=True)
        return 0
    finally:
        await cache.stop()
        await client.close()


def _start_keep_awake() -> Optional[subprocess.Popen]:
    """caffeinate -i -w <pid> / `pmset -c sleep 0` (global setting)
    """
    if shutil.which("caffeinate") is None:
        return None
    try:
        return subprocess.Popen(
            ["caffeinate", "-i", "-w", str(os.getpid())],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        return None


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--endpoint", default="tcp://127.0.0.1:5570")
    p.add_argument("--n", type=int, default=200, help="100 each exchange restricted by _MAX_PER_EXCHANGE")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--minutes", type=int, default=325, help="stress test duration (minutes), default 325 ≈ 9:35→15:00")
    p.add_argument("--out", default="result/stress_parquet")
    args = p.parse_args()

    tickers = sample_universe(args.n, args.seed)
    print(f"[stress] sample from universe  {len(tickers)}  (seed={args.seed})", flush=True)

    keep = _start_keep_awake()
    if keep is not None:
        print("[stress] caffeinate -i ready", flush=True)
    try:
        return asyncio.run(run(args.endpoint, tickers, args.minutes, args.out))
    finally:
        if keep is not None:
            keep.terminate()


if __name__ == "__main__":
    # poetry run python scripts/stress_live.py --endpoint tcp://127.0.0.1:5570 --n 200 --minutes 325 --out result/stress_parquet
    raise SystemExit(main())
