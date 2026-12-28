"""Tests for the swing bot (IBS) and its coexistence with the scalper. No network."""
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS

import pandas as pd

import scalper as sc
import swing as sw


def test_ibs_math():
    assert sw.ibs(110, 100, 100) == 0 and sw.ibs(110, 100, 110) == 1 and sw.ibs(100, 100, 100) == 0.5


def test_decide_buy_hold_sell():
    assert sw.decide(False, 0.1, 0) == "buy"
    assert sw.decide(False, 0.5, 0) == "wait"
    assert sw.decide(True, 0.1, 1) == "hold"           # closed weak again -> one more day
    assert sw.decide(True, 0.6, 1) == "sell"
    assert sw.decide(True, 0.1, sw.CFG["max_days"]) == "sell"   # never hold forever


def test_size_small_and_never_leveraged():
    assert sw.qty_for(100_000, 100_000, 300) == 33          # 10% of the account
    assert sw.qty_for(100_000, 1_000, 300) == 3             # capped by cash, no margin
    assert sw.qty_for(100_000, -5_000, 300) == 0


def test_timing_plan():
    assert sw.minutes_plan(95) == 90                        # early run waits (GitHub starts runs late)
    assert sw.minutes_plan(200) == "skip"                   # too early: a later scheduled run handles today
    assert sw.minutes_plan(1) == "late"
    assert sw.minutes_plan(35) == 30
    assert sw.minutes_plan(4) == 0


class FakeTrading:
    def __init__(self, positions=(), fill="300.0"):
        self.positions, self.orders, self.fill, self.cancelled = list(positions), [], fill, 0

    def get_clock(self):
        now = datetime.now(timezone.utc)
        return NS(is_open=True, timestamp=now, next_close=now + timedelta(minutes=5))

    def get_account(self):
        return NS(equity="100000", cash="90000", last_equity="100000", buying_power="200000")

    def get_all_positions(self):
        return self.positions

    def submit_order(self, req):
        self.orders.append(req)
        return NS(id=f"o{len(self.orders)}")

    def get_order_by_id(self, oid):
        n = int(self.orders[int(oid[1:]) - 1].qty)
        return NS(status="filled", filled_qty=str(n), filled_avg_price=self.fill)

    def get_orders(self, req):
        return []

    def cancel_order_by_id(self, oid):
        self.cancelled += 1


def _swing(monkeypatch, tmp_path, trading, last_price, state=None):
    monkeypatch.setattr(sw, "TRADES", str(tmp_path / "s.jsonl"))
    monkeypatch.setattr(sw, "STATE", str(tmp_path / "state.json"))
    monkeypatch.setattr(sw, "DECIDED", str(tmp_path / "decided.txt"))
    if state:
        (tmp_path / "state.json").write_text(json.dumps(state))
    monkeypatch.setattr(sw.time, "sleep", lambda *_: None)
    b = sw.Swing.__new__(sw.Swing)
    b.t, b.dry = trading, False
    b.state = state or {}
    now = datetime.now(timezone.utc)   # bars span today's session up to now (bars_cover_day checks it)
    ss = (now + timedelta(minutes=5)).astimezone(sw.ZoneInfo("America/New_York")).replace(
        hour=9, minute=30, second=0, microsecond=0)
    idx = pd.date_range(min(ss.astimezone(timezone.utc), now - timedelta(minutes=380)), now, periods=380)
    bars = pd.DataFrame({"high": 310.0, "low": 290.0, "close": 300.0}, index=idx)
    b.today_bars = lambda sym, start: bars
    b.last_price = lambda sym: last_price
    return b


def test_buys_weak_close_with_broker_stop(monkeypatch, tmp_path):
    t = FakeTrading()
    b = _swing(monkeypatch, tmp_path, t, last_price=291.0)     # IBS 0.05
    b.run(now_mode=True)
    buy, stop = t.orders
    assert buy.side.value == "buy" and int(buy.qty) == 34          # $10k / $291
    assert stop.side.value == "sell" and abs(float(stop.stop_price) - 282.0) < 0.01
    assert json.loads((tmp_path / "s.jsonl").read_text().splitlines()[0])["side"] == "buy"


def test_sells_after_bounce(monkeypatch, tmp_path):
    pos = NS(symbol="SMH", qty="33", avg_entry_price="291.0")
    t = FakeTrading([pos], fill="305.0")
    st = {"SMH": {"entry": 291.0, "qty": 33, "days": 0, "last_day": "2000-01-01"}}
    b = _swing(monkeypatch, tmp_path, t, last_price=305.0, state=st)   # IBS 0.75
    b.run(now_mode=True)
    assert t.orders[0].side.value == "sell"
    row = json.loads((tmp_path / "s.jsonl").read_text().splitlines()[-1])
    assert row["side"] == "sell" and row["pnl"] == round((305 - 291) * 33, 2)
    assert json.loads((tmp_path / "state.json").read_text()) == {}


def test_decides_only_once_per_day(monkeypatch, tmp_path):
    # several scheduled runs per day (GitHub starts them late): the 2nd one must not trade again
    t = FakeTrading()
    b = _swing(monkeypatch, tmp_path, t, last_price=291.0)     # IBS 0.05 -> buy
    b.run(now_mode=False)
    assert len(t.orders) == 2                                    # buy + stop
    t.positions = [NS(symbol="SMH", qty="34", avg_entry_price="291.0")]
    t.get_orders = lambda req: [NS(id="o2", symbol="SMH")]       # its stop is at the broker
    b2 = _swing(monkeypatch, tmp_path, t, last_price=309.0, state=b.state)   # bounced: would sell
    b2.run(now_mode=False)
    assert len(t.orders) == 2                                    # no same-day sell


def test_refuses_live_money(monkeypatch):
    monkeypatch.setenv("ALPACA_API_KEY", "k")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "s")
    monkeypatch.setenv("PAPER", "false")
    try:
        sw.Swing()
        assert False, "must refuse"
    except SystemExit as e:
        assert "paper" in str(e).lower()


def test_scalper_leaves_swing_position_alone(monkeypatch):
    closed = []
    b = sc.Scalper.__new__(sc.Scalper)
    b.t = NS(get_all_positions=lambda: [NS(symbol="SMH", qty="33", avg_entry_price="300", current_price="301"),
                                        NS(symbol="GLD", qty="5", avg_entry_price="200", current_price="201")])
    b.close = lambda sym, why, px: closed.append(sym)
    b.trades = {}
    b.adopt_positions()
    assert closed == ["GLD"]


def test_scalper_run_starts_swing_if_github_skips_its_schedule():
    # 12-08/12-09: no scheduled runs fired; a finished scalper run hands over to the swing bot (live paper)
    wf = open(".github/workflows/scalper.yml").read()
    assert "actions: write" in wf
    assert "workflows/swing.yml/dispatches" in wf and "inputs[dry_run]=false" in wf
    assert "inputs.dry_run != true" in wf          # a dry scalper run never starts a live swing run
    assert "swing_decided.txt" in wf               # not if swing already decided today
    assert 'select(.status!="completed")' in wf    # not if a swing run is already waiting
    assert "PAPER: \"true\"" in open(".github/workflows/swing.yml").read()


class StickyStopTrading(FakeTrading):
    """The broker keeps the stop 'open' for a moment after the cancel and rejects the first sell
    (what happened live on 2026-12-16: 'insufficient qty available ... held_for_orders 24')."""
    def __init__(self, *a, reject_sells=1, **k):
        super().__init__(*a, **k)
        self.open = [NS(id="stop1", symbol="SMH")]
        self.reject_sells, self.polls = reject_sells, 0

    def get_orders(self, req):
        self.polls += 1
        return list(self.open)

    def cancel_order_by_id(self, oid):
        self.cancelled += 1
        self.open = [o for o in self.open if o.id != oid]

    def submit_order(self, req):
        if req.side.value == "sell" and getattr(req, "stop_price", None) is None and self.reject_sells:
            self.reject_sells -= 1
            raise RuntimeError("insufficient qty available for order")
        if getattr(req, "stop_price", None) is not None:
            self.open.append(NS(id="stop2", symbol="SMH"))
        return super().submit_order(req)


def test_sell_cancels_stop_and_retries(monkeypatch, tmp_path):
    pos = NS(symbol="SMH", qty="24", avg_entry_price="291.0")
    t = StickyStopTrading([pos], fill="305.0")
    st = {"SMH": {"entry": 291.0, "qty": 24, "days": 1, "last_day": "2000-01-01"}}
    b = _swing(monkeypatch, tmp_path, t, last_price=305.0, state=st)
    b.run(now_mode=True)
    assert t.cancelled == 1 and t.orders[-1].side.value == "sell"
    row = json.loads((tmp_path / "s.jsonl").read_text().splitlines()[-1])
    assert row["side"] == "sell" and row["pnl"] == round((305 - 291) * 24, 2)


def test_failed_sell_puts_stop_back(monkeypatch, tmp_path):
    import pytest
    pos = NS(symbol="SMH", qty="24", avg_entry_price="291.0")
    t = StickyStopTrading([pos], fill="305.0", reject_sells=99)
    st = {"SMH": {"entry": 291.0, "qty": 24, "days": 1, "last_day": "2000-01-01"}}
    b = _swing(monkeypatch, tmp_path, t, last_price=305.0, state=st)
    with pytest.raises(SystemExit):
        b.run(now_mode=True)
    assert any(getattr(o, "stop_price", None) for o in t.orders)     # stop is back at the broker
    assert not (tmp_path / "decided.txt").exists()                   # next run tries again


def test_missing_stop_is_put_back_even_when_market_closed(monkeypatch, tmp_path):
    pos = NS(symbol="SMH", qty="24", avg_entry_price="417.36")
    t = FakeTrading([pos])
    t.get_clock = lambda: NS(is_open=False)
    b = _swing(monkeypatch, tmp_path, t, last_price=435.0,
               state={"SMH": {"entry": 417.36, "qty": 24, "days": 2, "last_day": "2026-12-15"}})
    b.run()
    (stop,) = t.orders
    assert stop.side.value == "sell" and int(stop.qty) == 24 and abs(float(stop.stop_price) - 392.32) < 0.01


def test_existing_stop_not_duplicated(monkeypatch, tmp_path):
    pos = NS(symbol="SMH", qty="24", avg_entry_price="417.36")
    t = FakeTrading([pos])
    t.get_orders = lambda req: [NS(id="s", symbol="SMH")]
    t.get_clock = lambda: NS(is_open=False)
    b = _swing(monkeypatch, tmp_path, t, last_price=435.0)
    b.run()
    assert t.orders == []


def test_bars_cover_day_sparse_iex_ok_but_gaps_not():
    ny = sw.ZoneInfo("America/New_York")
    start = datetime(2026, 12, 28, 9, 30, tzinfo=ny)
    now = datetime(2026, 12, 28, 15, 55, tzinfo=ny)
    # 292 sparse bars spread over the whole session (the 12-28 case) -> usable
    idx = pd.date_range(start.astimezone(timezone.utc), now.astimezone(timezone.utc), periods=292)
    df = pd.DataFrame({"high": 1.0, "low": 1.0}, index=idx)
    assert sw.bars_cover_day(df, start, now)
    assert not sw.bars_cover_day(None, start, now)
    assert not sw.bars_cover_day(df.iloc[:50], start, now)                    # too few
    assert not sw.bars_cover_day(df[df.index > idx[150]], start, now)           # missing the morning
    assert not sw.bars_cover_day(df[df.index < idx[200]], start, now)           # stale (no recent bars)
