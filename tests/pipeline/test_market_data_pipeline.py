#! /usr/bin/env python3

from __future__ import annotations

import asyncio
import datetime
import logging
import socket

import polars as pl
import pytest
import zmq
import zmq.asyncio

from bt_studio.plugins.zmq_client import ZmqClient
from bt_studio.plugins.zmq_client.codec import EOF, decode_payload, encode_response
from bt_studio.plugins.xtp import QuoteSubscribeError, TopkQuoteCache
from bt_studio.trade import current_universe
from bt_studio.trade.data import snapshot_to_bars
from bt_studio.utils.math_func import entry_bar_idx

YM = 202611
SIDS = [f"60{i:04d}" for i in range(10)]  
PRECLOSE = 10.0
HFQ_SCALES = {"600000": 2.0}  


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _session_minutes() -> list[int]:
    """240 09:31..11:30 + 13:01..15:00"""
    mins = list(range(9 * 60 + 31, 11 * 60 + 31))
    mins += list(range(13 * 60 + 1, 15 * 60 + 1))
    assert len(mins) == 240
    return mins


def _build_ticks(sids: list[str], day: int) -> list[dict]:
    ticks = []
    for b, m in enumerate(_session_minutes()):
        hh, mm = divmod(m, 60)
        dt = day * 1_000_000_000 + hh * 10_000_000 + mm * 100_000
        for sid in sids:
            ticks.append({
                "ticker": sid,
                "last_price": PRECLOSE + (b + 1) * 0.01,
                "pre_close_price": PRECLOSE,
                "upper_limit_price": PRECLOSE * 1.1,
                "lower_limit_price": PRECLOSE * 0.9,
                "qty": float((b + 1) * 1000),
                "turnover": float((b + 1) * 10000),
                "data_time": dt,
            })
    return ticks


async def _serve(
    port: int,
    ticks: list[dict],
    sub_ack: dict | None = None,
    calls: list | None = None,
    sub_errors: dict | None = None,
) -> None:
    """XTP ROUTER mock: subscribe_events / (un)subscribe_market_data / ping。

    ``sub_ack`` 覆盖订阅应答 (默认 ``{"ret": 0}``; 含 ``"error"`` 键则回 error 帧);
    ``calls`` 记录收到的 ``(method, params)`` 供订阅契约断言;
    ``sub_errors`` {ticker: error} 指定逐只订阅失败 (真实 XTP 在 ack 之后逐只回调 onSubMarketData)。
    """
    ctx = zmq.asyncio.Context()
    router = ctx.socket(zmq.ROUTER)
    router.bind(f"tcp://127.0.0.1:{port}")
    ev: dict[bytes, bytes] = {}  # events 流句柄: 逐只订阅回调要从它推给客户端
    try:
        while True:
            ident, rid, payload = await router.recv_multipart()
            req = decode_payload(payload)
            method = req["method"]
            if calls is not None:
                calls.append((method, req.get("params")))
            if method == "quote.subscribe_events":
                ev = {"ident": ident, "rid": rid}
                await router.send_multipart([ident, rid, encode_response({"subscribed": True})])
                for t in ticks:
                    await router.send_multipart(
                        [ident, rid, encode_response({"event": "onDepthMarketData", "data": t})]
                    )
            elif method == "quote.subscribe_market_data" and sub_ack is not None:
                body = encode_response(error=sub_ack["error"]) if "error" in sub_ack else encode_response(sub_ack)
                await router.send_multipart([ident, rid, body])
                await router.send_multipart([ident, rid, EOF])
            elif method == "quote.subscribe_market_data":
                await router.send_multipart([ident, rid, encode_response({"ret": 0})])
                await router.send_multipart([ident, rid, EOF])
                for spec in (req.get("params") or {}).get("tickers", []):
                    err = (sub_errors or {}).get(spec["ticker"], {"error_id": 0, "error_msg": ""})
                    frame = encode_response({"event": "onSubMarketData", "data": spec, "error": err})
                    await router.send_multipart([ev["ident"], ev["rid"], frame])
            elif method == "quote.unsubscribe_market_data":
                await router.send_multipart([ident, rid, encode_response({"ret": 0})])
                await router.send_multipart([ident, rid, EOF])
            elif method == "ping":
                await router.send_multipart([ident, rid, encode_response({"pong": True})])
                await router.send_multipart([ident, rid, EOF])
    finally:
        router.close()
        ctx.term()


async def _run(tmp_path) -> None:
    ticks = _build_ticks(SIDS, day=20261120)
    n_ticks = len(ticks)  # 2400

    port = _free_port()
    srv = asyncio.create_task(_serve(port, ticks))

    client = ZmqClient(f"tcp://127.0.0.1:{port}", timeout=10.0, rcvhwm=65536)
    cache = TopkQuoteCache(client, SIDS, hfq_scales=HFQ_SCALES)
    try:
        ack = await cache.start()
        assert ack["result"]["ret"] == 0, "quote.subscribe_market_data 未应答"

        for _ in range(400):
            if cache.ticks_ingested >= n_ticks:
                break
            await asyncio.sleep(0.01)
        assert cache.ticks_ingested == n_ticks, f"丢 tick: {cache.ticks_ingested}/{n_ticks}"

        entry = entry_bar_idx()
        assert entry == 230
        assert len(cache.snapshot_bars(up_to_bar_idx=229)["sid"]) == len(SIDS) * 230
        snap = cache.snapshot_bars(up_to_bar_idx=entry)
        assert len(snap["sid"]) == len(SIDS) * (entry + 1), "快照 bar 数不符"

        bars = snapshot_to_bars(snap, datetime.date(2026, 11, 20))
        assert bars.height == len(SIDS) * (entry + 1)
        assert set(bars.columns) == {"day", "sid", "bar_idx", "open", "high", "low", "close", "volume", "amount"}

        # 600000 (hfq=2.0) close = (preclose + (b+1)*0.01) * 2.0
        row = bars.filter((pl.col("sid") == b"600000") & (pl.col("bar_idx") == entry))
        assert abs(row["close"][0] - (PRECLOSE + (entry + 1) * 0.01) * 2.0) < 1e-9
        # (600001) close = preclose + (b+1)*0.01
        row2 = bars.filter((pl.col("sid") == b"600001") & (pl.col("bar_idx") == entry))
        assert abs(row2["close"][0] - (PRECLOSE + (entry + 1) * 0.01)) < 1e-9

        out = tmp_path / "market_snapshot.parquet"
        bars.write_parquet(out)
        back = pl.read_parquet(out)
        assert back.height == bars.height
        assert set(back.columns) == set(bars.columns)
        assert back.filter((pl.col("sid") == b"600000") & (pl.col("bar_idx") == entry))["close"][0] == pytest.approx(
            (PRECLOSE + (entry + 1) * 0.01) * 2.0
        )
    finally:
        await cache.stop()
        await client.close()
        srv.cancel()
        try:
            await srv
        except asyncio.CancelledError:
            pass


def test_market_data_pipeline_lossless_to_parquet(tmp_path, monkeypatch):
    """10% universe → zmq_client → XTP 行情 → parquet"""
    monkeypatch.setattr(
        "bt_studio.tune.node_prepare_macro",
        lambda cc: {"universe_sids": {YM: [s.encode() for s in SIDS]}},
    )
    sids = current_universe({"min_amount_rank": 0.90}, YM)
    assert sids == [s.encode() for s in SIDS]

    # 2. 全链路: zmq_client → TopkQuoteCache → snapshot → parquet
    asyncio.run(_run(tmp_path))


# ---------------------------------------------------------------------------
# TopkQuoteCache 订阅契约: start() 校验应答, stop() 退订释放 XTP 订阅
# ---------------------------------------------------------------------------

def _start_then_stop(sub_ack: dict | None, calls: list, sub_errors: dict | None = None) -> None:
    """起 mock 服务端 + cache, start() 后立即 stop(); ``calls`` 收集服务端看到的 RPC。"""
    port = _free_port()
    ticks = _build_ticks(SIDS[:2], day=20261120)

    async def scenario():
        srv = asyncio.create_task(_serve(port, ticks, sub_ack=sub_ack, calls=calls, sub_errors=sub_errors))
        client = ZmqClient(f"tcp://127.0.0.1:{port}", timeout=2.0, rcvhwm=65536)
        cache = TopkQuoteCache(client, SIDS[:2], hfq_scales={})
        try:
            await cache.start()
        finally:
            await cache.stop()
            await client.close()
            srv.cancel()
            try:
                await srv
            except asyncio.CancelledError:
                pass

    asyncio.run(scenario())


def test_quote_cache_stop_unsubscribes_after_successful_subscribe():
    """订阅成功后 stop() 必须退订: 服务端在客户端断开时不会自动退订, 否则订阅跨客户端累积。"""
    calls: list = []
    _start_then_stop(None, calls)

    unsub = [params for method, params in calls if method == "quote.unsubscribe_market_data"]
    assert len(unsub) == 1
    assert [t["ticker"] for t in unsub[0]["tickers"]] == SIDS[:2]


@pytest.mark.parametrize(
    "sub_ack",
    [
        {"ret": -1, "error": "quote disconnected"},  # 服务端在, 但行情未登录/断线
        {"error": {"code": 500, "message": "ValueError: bad ticker spec"}},  # handler 抛错 → error 帧
    ],
)
def test_quote_cache_start_raises_on_failed_subscribe(sub_ack):
    """订阅被拒时 start() 必须抛错 (不得带着空行情静默运行), 且 stop() 不发退订 (无订阅可释放)。"""
    calls: list = []
    with pytest.raises(RuntimeError, match="quote.subscribe_market_data failed"):
        _start_then_stop(sub_ack, calls)
    assert "quote.unsubscribe_market_data" not in [method for method, _ in calls]


def test_quote_cache_start_raises_on_per_ticker_subscribe_failure():
    """真实 XTP: subscribeMarketData 恒返回 0, 额度不足 (11200008) 只在逐只回调里体现。
    start() 必须据此抛带明细的错 (否则引擎带着部分标的静默运行), 且 stop() 仍退订 (释放已订上的)。"""
    calls: list = []
    err = {"error_id": 11200008, "error_msg": "tickers or sessions used up"}
    pattern = r"quote subscribe failed for 1/2 tickers.*600001: 11200008 tickers or sessions used up"
    with pytest.raises(QuoteSubscribeError, match=pattern) as exc_info:
        _start_then_stop(None, calls, sub_errors={"600001": err})
    assert exc_info.value.failures == {"600001": (11200008, "tickers or sessions used up")}
    assert "quote.unsubscribe_market_data" in [method for method, _ in calls]


class _FakeClient:
    """只实现 call() 的鸭子类型客户端: 用于单独验证 stop() 的退订失败留痕。"""

    def __init__(self, ack: dict):
        self.ack = ack

    async def call(self, method: str, params: dict) -> dict:
        return self.ack


def test_quote_cache_stop_warns_when_unsubscribe_rejected(caplog):
    """退订被拒必须留痕: 服务端曾因原生方法名拼错 (应为 unSubscribeMarketData) 恒回 error 帧,
    而 stop() 把应答直接丢弃, 导致"退订从未生效"无人察觉。"""
    ack = {"error": {"code": 500, "message": "AttributeError: unsubscribeMarketData"}}
    cache = TopkQuoteCache(_FakeClient(ack), SIDS[:2], hfq_scales={})
    cache._subscribed = True
    with caplog.at_level(logging.WARNING, logger="bt_studio.plugins.xtp.quote_cache"):
        asyncio.run(cache.stop())
    assert any("quote.unsubscribe_market_data failed" in r.getMessage() for r in caplog.records)


def test_quote_cache_feed_age_tracks_ingested_ticks():
    """行情新鲜度信号: 未收到行情时 on_elapsed()=inf, 摄取到 tick 后回落到近 0。"""
    port = _free_port()
    ticks = _build_ticks(SIDS[:2], day=20261120)

    async def scenario():
        srv = asyncio.create_task(_serve(port, ticks))
        client = ZmqClient(f"tcp://127.0.0.1:{port}", timeout=2.0, rcvhwm=65536)
        cache = TopkQuoteCache(client, SIDS[:2], hfq_scales={})
        assert cache.on_elapsed() == float("inf")
        try:
            await cache.start()
            for _ in range(200):
                if cache.ticks_ingested >= 2:
                    break
                await asyncio.sleep(0.01)
            assert cache.ticks_ingested >= 2
            assert 0.0 <= cache.on_elapsed() < 5.0
        finally:
            await cache.stop()
            await client.close()
            srv.cancel()
            try:
                await srv
            except asyncio.CancelledError:
                pass

    asyncio.run(scenario())
