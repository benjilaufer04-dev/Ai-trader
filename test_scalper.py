"""Scalper rules, no network."""
from datetime import datetime, timedelta, timezone

import pandas as pd

import scalper as sc


def bars(closes, vols=None, opens=None):
    n = len(closes)
    vols = vols or [1000] * n
    opens = opens or [c - 0.05 for c in closes]
    return pd.DataFrame({"open": opens, "high": [c + 0.02 for c in closes], "low": [c - 0.1 for c in closes],
                         "close": closes, "volume": vols})


def test_breakout_on_volume_is_a_buy():
    closes = [100 + i * 0.02 for i in range(30)] + [101.5]
    vols = [1000] * 30 + [3000]
    assert sc.entry_signal(bars(closes, vols)) > 1.3


def test_no_buy_without_volume_or_in_downtrend():
    closes = [100 + i * 0.02 for i in range(30)] + [101.5]
    assert sc.entry_signal(bars(closes)) == 0                       # normal volume
    down = [110 - i * 0.2 for i in range(30)] + [104.5]
    assert sc.entry_signal(bars(down, [1000] * 30 + [3000])) == 0   # below VWAP / EMAs down


def T(entry=100.0):
    return {"entry": entry, "stop": entry * 0.992, "target": entry * 1.016,
            "opened": datetime.now(timezone.utc), "best": entry}


def test_stop_and_target():
    now = datetime.now(timezone.utc)
    assert "stop" in sc.manage(T(), 99.1, now)
    assert "target" in sc.manage(T(), 101.7, now)
    assert sc.manage(T(), 100.2, now) is None


def test_breakeven_then_lock():
    now, t = datetime.now(timezone.utc), T()
    sc.manage(t, 100.9, now); assert t["stop"] == 100
    sc.manage(t, 101.3, now); assert round(t["stop"], 2) == 100.6
    assert "stop" in sc.manage(t, 100.5, now)   # gave back -> still a +0.6% win


def test_time_stop():
    t = T(); t["opened"] -= timedelta(minutes=25)
    assert "time" in sc.manage(t, 100.1, datetime.now(timezone.utc))


def test_size_is_big_but_capped():
    assert sc.size(100_000, 400_000, 50, 0) == 2000          # 1x equity
    assert sc.size(100_000, 50_000, 50, 1) == 950            # limited by buying power
    assert sc.size(100_000, 400_000, 50, 2) == 0             # max 2 positions


def test_best_trend_picks_strongest_uptrend():
    up = bars([100 + i * 0.05 for i in range(30)])
    up_more = bars([100 + i * 0.1 for i in range(30)])
    down = bars([110 - i * 0.2 for i in range(30)])
    assert sc.best_trend({"A": up, "B": up_more, "C": down}) == "B"
    assert sc.best_trend({"C": down}) is None


def test_no_chasing_extended_moves():
    # strong breakout on volume, but the price ran far above the day's VWAP -> skip
    closes = [100] * 25 + [101, 102, 103, 104, 105] + [106.5]
    vols = [1000] * 30 + [3000]
    assert sc.entry_signal(bars(closes, vols)) == 0


def test_backtest_breakdown_groups_by_symbol_and_time():
    import backtest as bt
    trades = [{"symbol": "TQQQ", "pnl": 100.0, "entry_min": 10},
              {"symbol": "TQQQ", "pnl": -50.0, "entry_min": 40},
              {"symbol": "NVDA", "pnl": -20.0, "entry_min": 45}]
    b = bt.breakdown(trades)
    assert b["by_symbol"]["TQQQ"] == {"n": 2, "pnl": 50.0, "pf": 2.0}
    assert b["by_symbol"]["NVDA"]["pf"] == 0
    assert b["by_entry_time"]["030-059m"]["n"] == 2
    assert bt.breakdown([]) == {"by_symbol": {}, "by_entry_time": {}}


class _O:
    def __init__(self, status, price=None, qty=None, id="x"):
        self.id, self.status, self.filled_avg_price, self.filled_qty = id, status, price, qty


class _T:
    """Fake broker: the order is partly filled first, then fully filled."""
    def __init__(self, seq):
        self.seq = list(seq)

    def get_order_by_id(self, _id):
        return self.seq.pop(0) if len(self.seq) > 1 else self.seq[0]


def _bot(seq, monkeypatch):
    monkeypatch.setattr(sc.time, "sleep", lambda *_: None)
    b = sc.Scalper.__new__(sc.Scalper)
    b.t = _T(seq)
    return b


def test_wait_fill_waits_for_full_fill(monkeypatch):
    from alpaca.trading.enums import OrderStatus
    b = _bot([_O(OrderStatus.PARTIALLY_FILLED, "43.9", "300"), _O(OrderStatus.FILLED, "43.98", "737")], monkeypatch)
    assert b.wait_fill(_O("new"), 737) == (43.98, 737)


def test_wait_fill_gives_up_with_partial(monkeypatch):
    b = _bot([_O("partially_filled", "10.0", "5")], monkeypatch)
    assert b.wait_fill(_O("new"), 9, tries=3) == (10.0, 5)


def test_close_records_real_fill_not_quote(monkeypatch, tmp_path):
    monkeypatch.setattr(sc, "TRADES", str(tmp_path / "t.jsonl"))
    b = _bot([_O("filled", "44.20", "737")], monkeypatch)
    b.dry, b.cooldown = False, {}
    b.trades = {"SQQQ": {"entry": 43.98, "qty": 737}}
    b.cancel_orders = lambda s: None
    b.t.close_position = lambda s: _O("new")
    b.close("SQQQ", "test", 44.23)
    import json
    row = json.loads(open(tmp_path / "t.jsonl").read())
    assert row["exit"] == 44.20 and row["pnl"] == round((44.20 - 43.98) * 737, 2)


def test_adoption_needs_goal_pf_and_small_drawdown():
    import backtest as bt
    cur = {"pnl": 1000.0}
    ok_train = {"pnl": 500.0}
    good = {"trades": 20, "pnl": 3000.0, "profit_factor": 1.5, "max_drawdown": -2000.0}
    assert bt.should_adopt(ok_train, good, cur)
    assert not bt.should_adopt(ok_train, dict(good, profit_factor=1.1), cur)   # weak edge
    assert not bt.should_adopt(ok_train, dict(good, max_drawdown=-6000.0), cur)  # >5% drawdown
    assert not bt.should_adopt({"pnl": -1.0}, good, cur)                        # loses on train
    assert not bt.should_adopt(ok_train, dict(good, pnl=900.0), cur)            # not better


def test_stops_early_only_when_flat_and_past_entry_window():
    cfg = dict(sc.CFG, entry_window_min=120)
    assert sc.nothing_left_today(0, 121, cfg)
    assert not sc.nothing_left_today(1, 121, cfg)      # still managing a trade
    assert not sc.nothing_left_today(0, 60, cfg)       # still looking for entries
    assert not sc.nothing_left_today(0, 300, dict(cfg, entry_window_min=999))


def test_older_ok_rejects_settings_worse_on_older_days():
    from backtest import older_ok
    cur = {"pnl": -1100.0, "max_drawdown": -8000.0}
    # the 11-24 case: new settings lost more and drew down 13.7% on Jun-Sep
    assert not older_ok({"pnl": -7700.0, "max_drawdown": -13700.0}, cur)
    # more profit but much deeper drawdown -> reject
    assert not older_ok({"pnl": 500.0, "max_drawdown": -12000.0}, cur)
    # not worse -> ok; no older data -> gate not applied
    assert older_ok({"pnl": 0.0, "max_drawdown": -9000.0}, cur)
    assert older_ok(None, None)


def test_session_open_is_930_et_on_normal_and_half_days():
    from datetime import datetime, timezone
    from zoneinfo import ZoneInfo
    et = ZoneInfo("America/New_York")
    normal = datetime(2026, 11, 25, 16, 0, tzinfo=et)
    half = datetime(2026, 11, 27, 13, 0, tzinfo=et)          # day after Thanksgiving
    summer = datetime(2026, 7, 15, 20, 0, tzinfo=timezone.utc)  # 16:00 EDT given in UTC
    for close in (normal, half, summer):
        o = sc.session_open(close).astimezone(et)
        assert (o.hour, o.minute) == (9, 30) and o.date() == close.astimezone(et).date()
    # on the half day the entry window must still be open 10 min after the open
    since = (datetime(2026, 11, 27, 9, 40, tzinfo=et) - sc.session_open(half)).total_seconds() / 60
    assert not sc.nothing_left_today(0, since)


def test_run_stop_at_respects_job_limit():
    from datetime import datetime, timedelta, timezone
    import scalper
    job = datetime(2026, 12, 3, 12, 10, tzinfo=timezone.utc)
    opened = datetime(2026, 12, 3, 14, 30, tzinfo=timezone.utc)
    close = datetime(2026, 12, 3, 21, 0, tzinfo=timezone.utc)
    # early run that waited 140 min for the open: capped at job start + 340 min (17:50), not open + 270
    assert scalper.run_stop_at(opened, 270, close, job, 340) == job + timedelta(minutes=340)
    # run that started at the open: the 270-minute limit comes first
    assert scalper.run_stop_at(opened, 270, close, opened, 340) == opened + timedelta(minutes=270)
    # no limits -> the close
    assert scalper.run_stop_at(opened, None, close) == close


def test_broker_hiccup_at_start_is_retried(monkeypatch):
    # 2026-12-18: one Alpaca 500 on /v2/positions at the open crashed the run (scalper missed 3.5h)
    from types import SimpleNamespace as NS
    monkeypatch.setattr(sc.time, "sleep", lambda s: None)
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError('{"code":50010000,"message":"internal server error occurred"}')
        return [NS(symbol="GLD", qty="5", avg_entry_price="200", current_price="201")]

    b = sc.Scalper.__new__(sc.Scalper)
    b.t = NS(get_all_positions=flaky)
    closed = []
    b.close = lambda sym, why, px: closed.append(sym)
    b.trades = {}
    b.adopt_positions()
    assert calls["n"] == 3 and closed == ["GLD"]


def test_retry_gives_up_after_the_last_try(monkeypatch):
    import pytest
    monkeypatch.setattr(sc.time, "sleep", lambda s: None)

    def broken():
        raise RuntimeError("down")
    with pytest.raises(RuntimeError):
        sc.with_retry(broken, tries=3)


def test_swing_handover_wait_does_not_hold_the_scalper_lock():
    # 12-18: run 1 crashed at the open, then slept 3h45m in the swing hand-over while holding the
    # "scalper" lock, so the replacement run 2 could not trade until 13:15 ET
    import yaml
    wf = yaml.safe_load(open(".github/workflows/scalper.yml"))
    assert "concurrency" not in wf
    assert wf["jobs"]["scalp"]["concurrency"]["group"] == "scalper"
    h = wf["jobs"]["handover"]
    assert "concurrency" not in h and h["needs"] == "scalp" and "always()" in h["if"]
    names = [s.get("name") for s in h["steps"]]
    assert "Make sure the swing bot runs today" in names and "Make sure the relay is running" in names
    assert "13:15" not in str(wf["jobs"]["scalp"]["steps"])   # the long wait is not in the trading job


def test_swing_handover_uses_todays_close_for_half_days():
    # 12-24 half day: the fixed 13:15 ET hand-over came after the 13:00 close -> no swing decision
    import yaml
    wf = yaml.safe_load(open(".github/workflows/scalper.yml"))
    step = [s for s in wf["jobs"]["handover"]["steps"] if s.get("name") == "Make sure the swing bot runs today"][0]
    run = step["run"]
    assert "paper-api.alpaca.markets/v2/clock" in run and "api.alpaca.markets" not in run.replace("paper-api.alpaca.markets", "")
    assert "165*60" in run and "today 13:15" in run          # close - 165 min, fixed 13:15 as fallback
    assert "ALPACA_API_KEY" in step["env"]
