"""Smoke tests for the backtest learning step and the strategy lab (synthetic data, no network)."""
import json

import numpy as np
import pandas as pd

import backtest as bt
import research as rs


def fake_minute_bars(symbols, days=6, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for s in symbols:
        frames = []
        for d in pd.bdate_range("2026-10-01", periods=days):
            idx = pd.date_range(d.tz_localize("America/New_York") + pd.Timedelta("9h30min"), periods=390,
                                freq="1min").tz_convert("UTC")
            c = 50 * np.exp(np.cumsum(rng.normal(0.0002, 0.002, 390)))
            o = np.r_[c[0], c[:-1]]
            v = rng.integers(1000, 5000, 390).astype(float)
            v[rng.integers(30, 380, 15)] *= 8          # some volume spikes -> signals
            x = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.001, "low": np.minimum(o, c) * 0.999,
                              "close": c, "volume": v}, index=pd.Index(idx, name="timestamp"))
            x["day"] = x.index.tz_convert("America/New_York").date
            frames.append(x)
        out[s] = pd.concat(frames)
    days = sorted({d for x in out.values() for d in x["day"].unique()})
    return out, days


def test_simulate_labels_trades_and_patterns_run():
    bars, days = fake_minute_bars(["TQQQ", "SQQQ", "QQQ"])
    ctx = bars.pop("QQQ")
    cfg = bt.with_params(dict(bt.sc.CFG), vol_mult=2.0, entry_window_min=999)
    trades = bt.simulate(bars, days, cfg, ctx=ctx)
    assert trades, "synthetic volume spikes should create trades"
    assert all(t["market"] in ("with", "against", "mixed", "n/a") for t in trades)
    assert all("vol_x" in t and "entry_min" in t for t in trades)
    rows = bt.patterns(trades[: len(trades) // 2], trades[len(trades) // 2:], min_n=1)
    assert rows and all(r["flag"] in ("", "AVOID", "FAVOR") for r in rows)


def test_patterns_flags_only_when_both_halves_agree():
    lose = [{"pnl": -100, "entry_min": 10, "market": "against"} for _ in range(8)]
    win = [{"pnl": 100, "entry_min": 10, "market": "with"} for _ in range(8)]
    rows = {(r["feature"], r["bucket"]): r["flag"] for r in bt.patterns(lose + win, lose + win)}
    assert rows[("market (QQQ)", "against")] == "AVOID"
    assert rows[("market (QQQ)", "with")] == "FAVOR"
    rows = {(r["feature"], r["bucket"]): r["flag"] for r in bt.patterns(lose, win)}
    assert rows[("market (QQQ)", "against")] == ""     # lost on train only -> not a lesson


def test_live_trades_get_same_context(tmp_path):
    bars, days = fake_minute_bars(["TQQQ", "QQQ"])
    ctx = bars.pop("QQQ")
    ts = pd.Timestamp(f"{days[2]} 10:30", tz="America/New_York").tz_convert("UTC")
    log = tmp_path / "t.jsonl"
    log.write_text("\n".join(json.dumps(r) for r in [
        {"ts": ts.isoformat(), "symbol": "TQQQ", "side": "buy", "qty": 1, "entry": 50, "signal_volume_x": 3.1},
        {"ts": (ts + pd.Timedelta("20min")).isoformat(), "symbol": "TQQQ", "side": "sell", "pnl": -5, "reason": "stop"}]))
    live = bt.live_trades_with_context(bars, ctx, str(log))
    assert len(live) == 1 and live[0]["entry_min"] == 60 and live[0]["market"] in ("with", "against", "mixed")


def test_research_lab_runs_and_placebo_destroys_order():
    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2020-01-02", "2025-12-31", tz="America/New_York")
    rows = []
    for s in ("SPY", "QQQ", "TQQQ"):
        c = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, len(dates))))
        rows.append(pd.DataFrame({"symbol": s, "timestamp": dates.tz_convert("UTC"), "open": c, "high": c * 1.01,
                                  "low": c * 0.99, "close": c, "volume": 1}))
    px = {f: pd.concat(rows).assign(date=lambda d: pd.to_datetime(d["timestamp"]).dt.tz_convert("America/New_York")
                                    .dt.normalize().dt.tz_localize(None)).pivot_table(index="date", columns="symbol",
                                                                                     values=f)
          for f in ("open", "high", "low", "close")}
    res = rs.evaluate(px, pd.Timestamp("2024-01-01"))
    assert "RSI(2) pullback" in res and "buy&hold" in res
    sh = rs.shuffled(px, 0)
    # same set of daily moves, different order
    a = np.sort((px["close"]["SPY"].pct_change().dropna()).round(10).values)
    b = np.sort((sh["close"]["SPY"].pct_change().dropna()).round(10).values)
    assert np.allclose(a[:50], b[:50]) and not np.allclose(px["close"]["SPY"].values[1:], sh["close"]["SPY"].values)


def test_near_close_check_runs(tmp_path):
    bars, days = fake_minute_bars(["SMH"], days=30)
    df = bars["SMH"].drop(columns="day").reset_index()
    df["symbol"] = "SMH"
    path = tmp_path / "m.csv.gz"
    df.to_csv(path, index=False)
    lines, res = rs.near_close_check(str(path), symbols=("SMH",), thr=0.5)
    assert "SMH" in res and res["SMH"]["days"] == 30 and res["SMH"]["trades"] > 0


def _day(o, h, l, c, post_open, post_low=None):
    """One day: a single 'pre' bar summarising the day up to 15:55, then one post bar."""
    pl = post_open if post_low is None else post_low
    return {"pre": [(o, h, l, c)], "post": [(post_open, post_open, pl, post_open)]}


def test_sim_swing_matches_live_rules():
    # day 0 closes weak -> buy at 100; day 1 bounces (IBS high) -> sell at 104
    days = [_day(110, 110, 99, 100, 100), _day(101, 105, 100, 104.5, 104)]
    t, why = rs.sim_swing(days, 0.2, 0.06)
    assert why == ["bounce"] and abs(t[0] - (0.04 - 2 * rs.COST)) < 1e-9


def test_sim_swing_stop_then_rebuy_same_day():
    # buy at 100 (stop 94); next day crashes to 88 (stop fills at 94), closes weak -> buys again at 88.5
    days = [_day(110, 110, 99, 100, 100), _day(99, 99, 88, 88.4, 88.5), _day(89, 93, 88.5, 92.9, 93)]
    t, why = rs.sim_swing(days, 0.2, 0.06)
    assert why == ["stop", "bounce"]
    assert abs(t[0] - (-0.06 - 2 * rs.COST)) < 1e-9 and t[1] > 0.04
    # same days without a stop: one trade held through the drop, sold on the bounce
    t2, why2 = rs.sim_swing(days, 0.2, 0)
    assert why2 == ["bounce"]
    assert len(t2) == 1 and t2[0] < 0


def test_sim_swing_gap_below_stop_fills_at_open_and_max_days():
    days = [_day(110, 110, 99, 100, 100), _day(90, 91, 89, 89.5, 89.5)]
    t, why = rs.sim_swing(days, 0.2, 0.06)
    assert why == ["stop"] and abs(t[0] - (-0.10 - 2 * rs.COST)) < 1e-9   # gapped to 90, not 94
    weak = [_day(110, 110, 99, 100, 100)] + [_day(100, 100, 99, 99.1, 99.1) for _ in range(6)]
    t, why = rs.sim_swing(weak, 0.2, 0)
    assert why[0] == "max days"


def test_swing_rules_check_runs(tmp_path):
    bars, _ = fake_minute_bars(["SMH"], days=30)
    rows = []
    for s, df in bars.items():
        d = df.drop(columns="day").reset_index()
        d["symbol"] = s
        rows.append(d)
    p = tmp_path / "m.csv"
    pd.concat(rows).to_csv(p, index=False)
    lines, res = rs.swing_rules_check(str(p), thr=0.5)
    assert any("stop" in l for l in lines) and "SMH stop 0.06" in res


def test_adoption_frozen(tmp_path):
    import json
    import backtest
    p = tmp_path / "params.json"
    p.write_text(json.dumps({"params": {}, "freeze_until": "2026-12-01"}))
    assert backtest.adoption_frozen(str(p), "2026-11-25") == "2026-12-01"
    assert backtest.adoption_frozen(str(p), "2026-12-01") == "2026-12-01"
    assert backtest.adoption_frozen(str(p), "2026-12-02") is None
    p.write_text(json.dumps({"params": {}}))
    assert backtest.adoption_frozen(str(p), "2026-11-25") is None
    assert backtest.adoption_frozen(str(tmp_path / "missing.json"), "2026-11-25") is None


def test_rule_check_passes_needs_all_parts_and_test_pf():
    import backtest
    s = lambda pnl, pf=1.5: {"pnl": pnl, "profit_factor": pf}
    cur = {"train": s(100), "test": s(100), "older": s(0)}
    assert backtest.rule_check_passes({"train": s(200), "test": s(150), "older": s(10)}, cur)
    assert not backtest.rule_check_passes({"train": s(200), "test": s(150), "older": s(-10)}, cur)
    assert not backtest.rule_check_passes({"train": s(200), "test": s(150, 1.2), "older": s(10)}, cur)
    assert backtest.RULE_CHECKS and all(isinstance(c, dict) and c for _, c in backtest.RULE_CHECKS)


def test_skip_open_min_blocks_early_entries():
    import backtest
    bars, days = fake_minute_bars(["TQQQ", "SQQQ"], days=10, seed=1)
    base = backtest.with_params(dict(backtest.sc.CFG), vol_mult=2.0, entry_window_min=999)
    all_t = backtest.simulate(bars, days, dict(base, skip_open_min=0))
    assert any(t["entry_min"] < 41 for t in all_t), "fixture should have early entries"
    late = backtest.simulate(bars, days, dict(base, skip_open_min=40))
    assert late and all(t["entry_min"] >= 41 for t in late)


def test_max_losses_per_symbol_stops_reentry_after_a_loss():
    import backtest
    bars, days = fake_minute_bars(["TQQQ", "SQQQ"], days=10, seed=1)
    base = backtest.with_params(dict(backtest.sc.CFG), vol_mult=2.0, entry_window_min=999)
    capped = backtest.simulate(bars, days, dict(base, max_losses_per_symbol=1))
    assert capped
    seen = {}
    for t in capped:                     # trades are appended in time order per day
        k = (t["day"], t["symbol"])
        assert not seen.get(k), "entered again after a loss in the same symbol that day"
        if t["pnl"] < 0:
            seen[k] = True
    free = backtest.simulate(bars, days, base)
    assert len(free) >= len(capped)


def test_skip_market_mixed_drops_mixed_entries():
    bars, days = fake_minute_bars(["TQQQ", "SQQQ", "QQQ"], days=10, seed=1)
    ctx = bars.pop("QQQ")
    cfg = bt.with_params(dict(bt.sc.CFG), vol_mult=2.0, entry_window_min=999)
    free = bt.simulate(bars, days, cfg, ctx=ctx)
    assert any(t["market"] == "mixed" for t in free), "fixture should have mixed-market entries"
    filt = bt.simulate(bars, days, dict(cfg, skip_market_mixed=1), ctx=ctx)
    assert filt and all(t["market"] != "mixed" for t in filt)
    # without QQQ bars the filter has nothing to judge by and changes nothing
    assert len(bt.simulate(bars, days, dict(cfg, skip_market_mixed=1))) == len(bt.simulate(bars, days, cfg))


def test_skip_symbols_removes_that_symbol_only():
    bars, days = fake_minute_bars(["TQQQ", "SQQQ"], days=10, seed=1)
    cfg = bt.with_params(dict(bt.sc.CFG), vol_mult=2.0, entry_window_min=999)
    free = bt.simulate(bars, days, cfg)
    assert any(t["symbol"] == "TQQQ" for t in free), "fixture should trade TQQQ"
    filt = bt.simulate(bars, days, dict(cfg, skip_symbols=("TQQQ",)))
    assert filt and all(t["symbol"] != "TQQQ" for t in filt)
    assert "skip_symbols" not in bt.sc.CFG   # never on in live


def test_setups_older_split_and_gate():
    import setups
    days = list(range(10))
    assert setups.split_older(days, 6, 4) == ([0, 1, 2, 3], [4, 5, 6, 7, 8, 9])
    assert setups.split_older(days, 6, 0) == ([], days)
    good = {"pnl": 100.0, "trades": 10}
    assert setups.passes(good, good)
    assert setups.passes(good, good, {"pnl": 1.0, "trades": 5})
    assert not setups.passes(good, good, {"pnl": -1.0, "trades": 5})
    assert not setups.passes(good, {"pnl": 100.0, "trades": 3})


def test_skip_symbols_drops_tqqq():
    import backtest
    bars, days = fake_minute_bars(["TQQQ", "SQQQ"], days=10, seed=1)
    base = backtest.with_params(dict(backtest.sc.CFG), vol_mult=2.0, entry_window_min=999)
    assert any(t["symbol"] == "TQQQ" for t in backtest.simulate(bars, days, base)), "fixture should trade TQQQ"
    cfg = dict(base, skip_symbols=("TQQQ",))
    assert all(t["symbol"] != "TQQQ" for t in backtest.simulate(bars, days, cfg))


def test_live_symbols_without_tqqq():
    import scalper
    assert "TQQQ" not in scalper.CFG["symbols"] or __import__("os").environ.get("SCALP_SYMBOLS")


def test_max_daymove_skips_entries_already_up_that_much():
    bars, days = fake_minute_bars(["TQQQ", "SQQQ"], days=10, seed=1)
    cfg = bt.with_params(dict(bt.sc.CFG), vol_mult=2.0, entry_window_min=999)
    free = bt.simulate(bars, days, cfg)
    cut = sorted(t["daymove"] for t in free)[len(free) // 2]   # median: some above, some below
    filt = bt.simulate(bars, days, dict(cfg, max_daymove=cut))
    assert filt and all(t["daymove"] < cut for t in filt)
    assert "max_daymove" not in bt.sc.CFG   # never on in live


def test_live_vs_backtest_matches_and_misses():
    import datetime as dt
    from backtest import live_vs_backtest
    d1, d2 = dt.date(2026, 12, 15), dt.date(2026, 12, 16)
    bt = [{"day": "2026-12-15", "symbol": "SQQQ", "entry_min": 40, "pnl": 500.0, "why": "target"},
          {"day": "2026-12-15", "symbol": "SOXL", "entry_min": 70, "pnl": -300.0, "why": "stop"},
          {"day": "2026-12-16", "symbol": "TSLA", "entry_min": 50, "pnl": 200.0, "why": "momentum"},
          {"day": "2026-12-01", "symbol": "TSLA", "entry_min": 50, "pnl": 999.0, "why": "momentum"}]   # not in days
    live = [{"day": "2026-12-15", "symbol": "SQQQ", "entry_min": 45, "pnl": -800.0, "why": "stop"},
            {"day": "2026-12-15", "symbol": "SOXL", "entry_min": 120, "pnl": -100.0, "why": "stop"},  # too far apart
            {"day": "2026-12-16", "symbol": "SOXS", "entry_min": 60, "pnl": 50.0, "why": "momentum"}]
    out = live_vs_backtest(bt, live, [d1, d2])
    s = out["summary"]
    assert s["bt_trades"] == 3 and s["live_trades"] == 3
    assert s["matched"] == 1 and s["matched_bt_pnl"] == 500 and s["matched_live_pnl"] == -800
    assert s["bt_only"] == 2 and s["bt_only_pnl"] == -100
    assert s["live_only"] == 2 and s["live_only_pnl"] == -50


def test_live_symbols_without_tsla():
    # TSLA dropped 12-18 (rule check passed TRAIN, TEST and OLDER)
    import scalper
    assert "TSLA" not in scalper.CFG["symbols"] or __import__("os").environ.get("SCALP_SYMBOLS")
    assert 'SCALP_SYMBOLS: "SQQQ,SOXL,SOXS"' in open(".github/workflows/scalper.yml").read()
    assert "PAPER: \"true\"" in open(".github/workflows/scalper.yml").read()


def test_rule_check_no_momentum_exit_never_exits_on_momentum():
    bars, days = fake_minute_bars(["TQQQ", "SQQQ"], days=10, seed=1)
    cfg = bt.with_params(dict(bt.sc.CFG), vol_mult=2.0, entry_window_min=999)
    change = dict(bt.RULE_CHECKS)[next(n for n, c in bt.RULE_CHECKS if c == {"momentum_exit": 0})]
    trades = bt.simulate(bars, days, dict(cfg, **change))
    assert trades and all(t["why"] != "momentum" for t in trades)


def test_by_month_splits_pnl_and_pf():
    trades = [{"day": "2026-10-01", "pnl": 300.0}, {"day": "2026-10-20", "pnl": -100.0},
              {"day": "2026-11-03", "pnl": -50.0}]
    m = bt.by_month(trades)
    assert list(m) == ["2026-10", "2026-11"]
    assert m["2026-10"] == {"n": 2, "pnl": 200.0, "pf": 3.0}
    assert m["2026-11"]["pf"] == 0.0 and m["2026-11"]["pnl"] == -50.0


def test_walkforward_is_out_of_sample_and_gated_keeps_incumbent():
    import walkforward as wf
    from datetime import date
    days = [date(2026, m, d) for m in (1, 2, 3, 4) for d in (5, 6, 7)]
    def tr(pnl): return [{"day": "x", "pnl": pnl, "why": "t"}]
    # cfg 0 (current): +10/day always. cfg 1: +100/day in Jan-Feb, -100/day after (overfit trap).
    per_cfg = [{d: tr(10) for d in days},
               {d: tr(100 if d.month <= 2 else -100) for d in days}]
    score = lambda s: s["pnl"]
    out = wf.walk_forward(per_cfg, days, 0, train_months=2, score=score, adopt=lambda a, b, c: True)
    assert [m for m, _, _ in out["fixed"]] == ["2026-03", "2026-04"]   # first 2 months are train only
    assert out["retune"][0][1] == 1                                    # picked on Jan-Feb only
    assert sum(t["pnl"] for t in out["retune"][0][2]) == -300          # ...and paid for it in March
    assert out["retune"][1][1] == 0                                    # Feb-Mar window -> back to cfg 0
    never = wf.walk_forward(per_cfg, days, 0, train_months=2, score=score, adopt=lambda a, b, c: False)
    assert all(k == 0 for _, k, _ in never["gated"])
    s = wf.summarize(out["fixed"])
    assert s["months_profitable"] == "2/2" and wf.has_edge(s)
    assert not wf.has_edge(wf.summarize(out["retune"]))


def test_walkforward_simulate_all_matches_simulate():
    import walkforward as wf
    bars, days = fake_minute_bars(["TQQQ", "SQQQ"], days=3)
    cfg = bt.with_params(dict(bt.sc.CFG), vol_mult=2.0, entry_window_min=999)
    per = wf.simulate_all(wf.split_by_day(bars, days), [cfg], workers=1)[0]
    flat = [t["pnl"] for d in days for t in per[d]]
    assert flat == [t["pnl"] for t in bt.simulate(bars, days, cfg)]


def test_flat_at_min_closes_trades_by_that_minute():
    bars, days = fake_minute_bars(["TQQQ", "SQQQ"], days=10, seed=1)
    cfg = bt.with_params(dict(bt.sc.CFG), vol_mult=2.0, entry_window_min=999)
    cut = dict(cfg, flat_at_min=250)
    trades = bt.simulate(bars, days, cut)
    assert trades and all(t["entry_min"] + t["minutes"] <= 250 or t["entry_min"] > 250 for t in trades)
    assert any(t["why"] == "handover" for t in trades) or not any(
        t["why"] == "eod" for t in bt.simulate(bars, days, cfg))
    assert "flat_at_min" not in bt.sc.CFG   # never on in live


def test_one_off_backtest_never_writes_latest_or_adopts():
    """12-30: a one-off (other symbols / long window) clashed with the nightly on latest.json.
    One-offs must be report-only: no latest.json, no adoption, no setups re-run."""
    import pathlib
    src = pathlib.Path(__file__).with_name("backtest.py").read_text()
    assert '"--one-off"' in src and "if not a.one_off:" in src and "a.adopt = False" in src
    wf = pathlib.Path(__file__).with_name(".github").joinpath("workflows", "backtest.yml").read_text()
    assert 'ONEOFF="--one-off"' in wf and "$ADOPT $ONEOFF" in wf and 'if [ -z "$ONEOFF" ]; then python setups.py' in wf
