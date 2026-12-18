"""Scalper: rule-based, 1-minute momentum scalping with big leveraged positions. PAPER ONLY.

No AI in the loop - fixed rules, checked every ~20 seconds:

ENTRY (long only; inverse ETFs like SQQQ/SOXS are how it profits from a fall)
  on the last COMPLETE 1-minute bar:
  - price above session VWAP            (buyers in control today)
  - EMA9 above EMA21                    (short-term trend up)
  - close breaks the high of the 5 bars before it (breakout)
  - green bar on volume >= 1.3x the 20-bar average (real push, not noise)
  - but NOT more than 2% above VWAP already (don't chase a move that already happened)
EXIT (whichever comes first)
  - stop-loss   -0.8% from entry, as a real stop order at the broker (fires instantly)
  - take-profit +1.6% (2x the risk)
  - at +0.8% the stop moves to breakeven; at +1.2% it locks in +0.6%
  - momentum dies: EMA9 < EMA21 and price < VWAP
  - time stop: 25 min without reaching +0.3%
  - everything is closed 10 min before the close (never holds overnight)
SIZE
  - each position = POSITION_X x account equity (default 1x; with 2 open that's 2x leverage)
  - max 2 positions at once (up to ~3x leverage; Alpaca paper allows 4x intraday)
  - account down DAILY_STOP_PCT (4%) on the day -> no new trades today
  - 10 min cooldown on a symbol after closing it

Usage:  python scalper.py                 run until the close (or --minutes N)
        python scalper.py --dry-run       print what it would do, no orders
"""
import argparse
import json
import logging
import math
import os
import time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd
from alpaca.data.enums import DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockLatestTradeRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.enums import QueryOrderStatus
from alpaca.trading.requests import (GetOrdersRequest, MarketOrderRequest, ReplaceOrderRequest,
                                     StopOrderRequest)
from dotenv import load_dotenv

load_dotenv()
log = logging.getLogger("scalper")


def _f(n, d):
    return float(os.getenv(n, d))


CFG = {
    "symbols": [s.strip().upper() for s in os.getenv(
        "SCALP_SYMBOLS", "SQQQ,SOXL,SOXS,TSLA").split(",") if s.strip()],
    "position_x": _f("POSITION_X", 1.0),        # each position = 1x equity
    "max_positions": int(_f("MAX_POSITIONS", 2)),
    "stop_pct": _f("STOP_PCT", 0.008),
    "target_pct": _f("TARGET_PCT", 0.016),
    "breakeven_at": _f("BREAKEVEN_AT", 0.008),
    "lock_at": _f("LOCK_AT", 0.012), "lock_pct": _f("LOCK_PCT", 0.006),
    "time_stop_min": _f("TIME_STOP_MIN", 25), "time_stop_needs": _f("TIME_STOP_NEEDS", 0.003),
    "vol_mult": _f("VOL_MULT", 1.3),
    "max_extension": _f("MAX_EXTENSION", 0.02),  # don't chase: skip if already >2% above VWAP
    "daily_stop_pct": _f("DAILY_STOP_PCT", 0.04),
    "cooldown_min": _f("COOLDOWN_MIN", 10),
    "skip_open_min": _f("SKIP_OPEN_MIN", 5), "flatten_before_close_min": _f("FLATTEN_MIN", 10),
    "no_new_before_close_min": _f("NO_NEW_MIN", 20),
    "loop_seconds": _f("LOOP_SECONDS", 20),
    "entry_window_min": _f("ENTRY_WINDOW_MIN", 999),  # only open new trades in the first N minutes
    "momentum_exit": _f("MOMENTUM_EXIT", 1),          # 1 = exit when EMA9<EMA21 & below VWAP
}
PARAMS_FILE = os.path.join(os.getenv("MEMORY_DIR", "memory"), "scalper_params.json")
if os.getenv("USE_TUNED_PARAMS", "true").lower() == "true" and os.path.exists(PARAMS_FILE):
    # Settings adopted by the nightly self-tuning (backtest.py) override the defaults/env.
    try:
        _p = json.load(open(PARAMS_FILE))["params"]
        CFG.update({k: v for k, v in _p.items() if k in CFG})
        CFG["breakeven_at"] = CFG["stop_pct"]
        CFG["lock_at"] = CFG["stop_pct"] * 1.5
        CFG["lock_pct"] = CFG["stop_pct"] * 0.75
    except Exception:
        pass
TRADES = os.path.join(os.getenv("MEMORY_DIR", "memory"), "scalper_trades.jsonl")
# Held overnight by the swing bot (swing.py) in the same account: the scalper never touches these.
SWING_SYMBOLS = {s.strip().upper() for s in os.getenv("SWING_SYMBOLS", "SMH").split(",") if s.strip()}


# ---------- pure logic (tested in test_scalper.py) ----------

def with_retry(fn, tries=6, wait=10, what="broker call"):
    """Call fn(); on a broker/network error wait and try again (2026-12-18: one Alpaca 500 on
    /v2/positions at the open crashed the run and the scalper sat out until 13:00 ET)."""
    for i in range(tries):
        try:
            return fn()
        except Exception as e:
            if i == tries - 1:
                raise
            log.warning("%s failed (%s) - retry %d/%d in %ds", what, str(e)[:120], i + 1, tries - 1, wait)
            time.sleep(wait)


def indicators(df):
    """df: today's 1-min bars (open/high/low/close/volume), oldest first."""
    c = df["close"]
    tp = (df["high"] + df["low"] + c) / 3
    return {
        "ema9": c.ewm(span=9, adjust=False).mean(),
        "ema21": c.ewm(span=21, adjust=False).mean(),
        "vwap": (tp * df["volume"]).cumsum() / df["volume"].cumsum().replace(0, math.nan),
        "vol_avg": df["volume"].rolling(20).mean(),
    }


def entry_signal(df, cfg=CFG):
    """Returns a strength score (>0 = buy) for the last complete bar, else 0."""
    if len(df) < 25:
        return 0
    ind = indicators(df)
    i = len(df) - 1
    close, open_ = df["close"].iloc[i], df["open"].iloc[i]
    vol, vavg = df["volume"].iloc[i], ind["vol_avg"].iloc[i - 1]
    prior_high = df["high"].iloc[i - 5:i].max()
    ok = (close > ind["vwap"].iloc[i] and ind["ema9"].iloc[i] > ind["ema21"].iloc[i]
          and close > prior_high and close > open_ and vavg > 0 and vol >= cfg["vol_mult"] * vavg
          and close / ind["vwap"].iloc[i] - 1 <= cfg["max_extension"])
    return float(vol / vavg) if ok else 0


def best_trend(bars):
    """For a forced trade: the symbol trending up hardest right now
    (above VWAP and EMA9 > EMA21), ranked by distance above VWAP. None if nothing is trending up."""
    best, best_score = None, 0
    for s, df in bars.items():
        if len(df) < 22:
            continue
        ind = indicators(df)
        c = df["close"].iloc[-1]
        ext = c / ind["vwap"].iloc[-1] - 1
        if ext > 0 and ind["ema9"].iloc[-1] > ind["ema21"].iloc[-1] and ext <= CFG["max_extension"]:
            score = ext
            if score > best_score:
                best, best_score = s, score
    return best


def momentum_dead(df):
    if len(df) < 22:
        return False
    ind = indicators(df)
    return bool(ind["ema9"].iloc[-1] < ind["ema21"].iloc[-1] and df["close"].iloc[-1] < ind["vwap"].iloc[-1])


def manage(trade, price, now, cfg=CFG):
    """trade: {"entry","stop","target","opened"(datetime),"best"}. Updates stop in place.
    Returns an exit reason or None."""
    trade["best"] = max(trade.get("best", price), price)
    gain_best = trade["best"] / trade["entry"] - 1
    if gain_best >= cfg["lock_at"]:
        trade["stop"] = max(trade["stop"], trade["entry"] * (1 + cfg["lock_pct"]))
    elif gain_best >= cfg["breakeven_at"]:
        trade["stop"] = max(trade["stop"], trade["entry"])
    if price <= trade["stop"]:
        return f"stop {trade['stop']:.2f}"
    if price >= trade["target"]:
        return f"target {trade['target']:.2f}"
    age = (now - trade["opened"]).total_seconds() / 60
    if age >= cfg["time_stop_min"] and gain_best < cfg["time_stop_needs"]:
        return f"time stop ({age:.0f} min, no follow-through)"
    return None


def session_open(close_at):
    """9:30 ET on the day of close_at. Regular US sessions always open at 9:30 ET; half days
    (e.g. the day after Thanksgiving) close early at 13:00, so 'close - 6.5h' would be wrong
    (6:30 ET -> the entry window looked over at the open and pre-market bars entered VWAP)."""
    et = close_at.astimezone(ZoneInfo("America/New_York"))
    return et.replace(hour=9, minute=30, second=0, microsecond=0)


def nothing_left_today(n_open, since_open_min, cfg=CFG):
    """True when the run can stop early: flat and past the entry window (no new trades can open).
    Trading is identical either way; stopping saves GitHub Actions minutes (free minutes ran out 2026-11-13)."""
    return n_open == 0 and since_open_min > cfg["entry_window_min"]


def size(equity, buying_power, price, n_open, cfg=CFG):
    usd = min(equity * cfg["position_x"], buying_power * 0.95)
    return int(usd // price) if price > 0 and n_open < cfg["max_positions"] else 0


# ---------- live loop ----------

class Scalper:
    def __init__(self, dry_run=False):
        key, sec = os.getenv("ALPACA_API_KEY", ""), os.getenv("ALPACA_SECRET_KEY", "")
        if not key or not sec:
            raise SystemExit("Missing ALPACA_API_KEY / ALPACA_SECRET_KEY")
        if os.getenv("PAPER", "true").lower() == "false":
            raise SystemExit("The scalper is a paper-trading experiment only. Refusing to run live.")
        self.t = TradingClient(key, sec, paper=True)
        self.d = StockHistoricalDataClient(key, sec)
        self.dry = dry_run
        self.trades, self.cooldown = {}, {}
        self.day_start_equity = float(with_retry(self.t.get_account, what="get account").last_equity)

    def bars(self, since):
        df = self.d.get_stock_bars(StockBarsRequest(symbol_or_symbols=CFG["symbols"], timeframe=TimeFrame.Minute,
                                                    start=since, feed=DataFeed.IEX)).df
        out = {}
        if df is None or df.empty:
            return out
        now_min = pd.Timestamp.now(tz="UTC").floor("min")
        for s in CFG["symbols"]:
            if s in df.index.get_level_values(0):
                x = df.xs(s).sort_index()
                out[s] = x[x.index < now_min]  # complete bars only
        return out

    def prices(self, syms):
        if not syms:
            return {}
        r = self.d.get_stock_latest_trade(StockLatestTradeRequest(symbol_or_symbols=list(syms), feed=DataFeed.IEX))
        return {s: float(v.price) for s, v in r.items()}

    def order(self, sym, qty, side):
        """Returns (fill_price, filled_qty). On 'insufficient buying power' retries with
        the size the broker says it will allow (day-trading buying power shrinks after round trips)."""
        if self.dry:
            log.info("  [dry-run] %s %s %s", side, qty, sym)
            return None, qty
        try:
            o = self.t.submit_order(MarketOrderRequest(symbol=sym, qty=qty, side=side, time_in_force=TimeInForce.DAY))
        except Exception as e:
            msg = str(e)
            if "insufficient buying power" not in msg or side != OrderSide.BUY:
                raise
            try:
                info = json.loads(msg)
                allowed = float(info["buying_power"]) * 0.95
                qty2 = int(qty * allowed / float(info["cost_basis"]))
            except Exception:
                qty2 = qty // 2
            log.info("  broker allows less buying power -> %s shares instead of %s", qty2, qty)
            if qty2 < 1:
                raise
            qty = qty2
            o = self.t.submit_order(MarketOrderRequest(symbol=sym, qty=qty, side=side, time_in_force=TimeInForce.DAY))
        return self.wait_fill(o, qty)

    def wait_fill(self, o, qty, tries=20):
        """Wait (up to ~10s) until the order is FULLY filled, then return (avg fill price, filled qty).
        Waiting for the full fill matters: a stop order sent while the buy is still partly open is
        rejected by the broker as a 'potential wash trade' (happened 2026-11-10 on SQQQ)."""
        for _ in range(tries):
            time.sleep(0.5)
            try:
                o = self.t.get_order_by_id(o.id)
            except Exception:
                continue
            status = str(getattr(o.status, "value", o.status)).lower()
            if status == "filled" and o.filled_avg_price:
                return float(o.filled_avg_price), int(float(o.filled_qty or qty))
        if getattr(o, "filled_avg_price", None):
            return float(o.filled_avg_price), int(float(o.filled_qty or qty))
        return None, qty

    def record(self, row):
        if self.dry:
            return
        os.makedirs(os.path.dirname(TRADES), exist_ok=True)
        with open(TRADES, "a") as f:
            f.write(json.dumps(row, default=str) + "\n")

    # --- stop orders held by the broker (trigger instantly, not on our 20s loop) ---
    def place_stop(self, sym):
        tr = self.trades[sym]
        if self.dry:
            return
        try:
            o = self.t.submit_order(StopOrderRequest(symbol=sym, qty=tr["qty"], side=OrderSide.SELL,
                                                     time_in_force=TimeInForce.DAY, stop_price=round(tr["stop"], 2)))
            tr["stop_order"] = str(o.id)
        except Exception as e:
            tr["stop_order"] = None  # retried every loop until the broker accepts it
            log.error("  STOP ORDER FAILED %s: %s (will retry; the loop still watches the stop)", sym, str(e)[:150])

    def move_stop(self, sym):
        tr = self.trades[sym]
        if self.dry or not tr.get("stop_order") or round(tr["stop"], 2) <= tr.get("stop_sent", 0):
            return
        try:
            o = self.t.replace_order_by_id(tr["stop_order"], ReplaceOrderRequest(stop_price=round(tr["stop"], 2)))
            tr["stop_order"], tr["stop_sent"] = str(o.id), round(tr["stop"], 2)
            log.info("  stop %s moved up to %.2f", sym, tr["stop"])
        except Exception as e:
            log.error("  STOP MOVE FAILED %s: %s", sym, str(e)[:150])

    def cancel_orders(self, sym):
        if self.dry:
            return
        try:
            for o in self.t.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[sym])):
                self.t.cancel_order_by_id(o.id)
            time.sleep(0.5)
        except Exception as e:
            log.error("  cancel orders %s: %s", sym, str(e)[:150])

    def open_trade(self, sym, fill, qty, now):
        self.trades[sym] = {"entry": fill, "qty": qty, "stop": fill * (1 - CFG["stop_pct"]),
                            "target": fill * (1 + CFG["target_pct"]), "opened": now, "best": fill}
        self.trades[sym]["stop_sent"] = round(self.trades[sym]["stop"], 2)
        self.place_stop(sym)

    def stopped_out(self, held):
        """Positions the broker's stop order already sold: record them."""
        for sym in [s for s in self.trades if s not in held]:
            tr = self.trades.pop(sym)
            price = tr["stop"]
            try:
                if tr.get("stop_order"):
                    o = self.t.get_order_by_id(tr["stop_order"])
                    price = float(o.filled_avg_price or price)
            except Exception:
                pass
            self.cooldown[sym] = datetime.now(timezone.utc) + timedelta(minutes=CFG["cooldown_min"])
            pnl = (price - tr["entry"]) * tr["qty"]
            log.info("EXIT  %-5s %d @ %.2f  P/L %+.2f (%+.2f%%)  [stop order filled at broker]", sym, tr["qty"],
                     price, pnl, (price / tr["entry"] - 1) * 100)
            self.record({"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "symbol": sym,
                         "side": "sell", "qty": tr["qty"], "entry": tr["entry"], "exit": price,
                         "pnl": round(pnl, 2), "reason": f"stop order {tr['stop']:.2f}"})

    def close(self, sym, reason, price):
        tr = self.trades.pop(sym, None)
        try:
            if not self.dry:
                self.cancel_orders(sym)  # free the shares held by the stop order
                o = self.t.close_position(sym)
                # log the real fill, not the last quote, so live P/L matches the account
                fill, _ = self.wait_fill(o, tr["qty"] if tr else 0) if getattr(o, "id", None) else (None, 0)
                price = fill or price
        except Exception as e:
            log.error("  CLOSE FAILED %s: %s", sym, e)
            return
        self.cooldown[sym] = datetime.now(timezone.utc) + timedelta(minutes=CFG["cooldown_min"])
        if tr:
            pnl = (price - tr["entry"]) * tr["qty"]
            log.info("EXIT  %-5s %d @ %.2f  P/L %+.2f (%+.2f%%)  [%s]", sym, tr["qty"], price, pnl,
                     (price / tr["entry"] - 1) * 100, reason)
            self.record({"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "symbol": sym,
                         "side": "sell", "qty": tr["qty"], "entry": tr["entry"], "exit": price,
                         "pnl": round(pnl, 2), "reason": reason})
        else:
            log.info("EXIT  %-5s (leftover position) [%s]", sym, reason)

    def adopt_positions(self):
        """On start: keep tracking our own symbols, close anything else (leftovers from other bots),
        except the swing bot's positions, which are meant to be held overnight."""
        for p in with_retry(self.t.get_all_positions, what="get positions"):
            sym, entry = p.symbol, float(p.avg_entry_price)
            if sym in SWING_SYMBOLS and sym not in CFG["symbols"]:
                log.info("LEAVE %s %s (swing bot position)", sym, p.qty)
                continue
            if sym in CFG["symbols"] and float(p.qty) > 0:
                self.cancel_orders(sym)
                self.open_trade(sym, entry, int(float(p.qty)), datetime.now(timezone.utc))
                log.info("ADOPT %s %s @ %.2f", sym, p.qty, entry)
            else:
                self.close(sym, "not a scalping symbol", float(p.current_price))

    def force_entry(self, session_start):
        """Owner asked for a trade now: buy the strongest up-trend among the scalping symbols."""
        bars = self.bars(session_start)
        s = best_trend(bars)
        if not s:
            log.info("FORCED TRADE: nothing is trending up right now - not buying into a falling market.")
            return
        acct = self.t.get_account()
        equity = float(acct.equity)
        price = float(bars[s]["close"].iloc[-1])
        qty = size(equity, float(acct.buying_power), price, len(self.trades))
        if qty < 1:
            log.info("FORCED TRADE: no room (max positions / buying power).")
            return
        now = datetime.now(timezone.utc)
        try:
            fill, qty = self.order(s, qty, OrderSide.BUY)
        except Exception as e:
            log.error("FORCED TRADE failed: %s", str(e)[:200])
            return
        fill = fill or price
        self.open_trade(s, fill, qty, now)
        log.info("FORCED ENTRY %s %d @ %.2f (= $%s) | stop %.2f target %.2f", s, qty, fill,
                 f"{qty*fill:,.0f}", self.trades[s]["stop"], self.trades[s]["target"])
        self.record({"ts": now.isoformat(timespec="seconds"), "symbol": s, "side": "buy", "qty": qty,
                     "entry": fill, "forced": True})

    def run(self, minutes=None, force=False, job_limit=None):
        job_started = datetime.now(timezone.utc)
        clock = with_retry(self.t.get_clock, what="get clock")
        while not clock.is_open:
            wait = (clock.next_open - clock.timestamp).total_seconds()
            if wait > 3 * 3600:
                log.info("Market closed, next open %s - exiting.", clock.next_open)
                return
            log.info("Waiting %.0f min for the open...", wait / 60)
            time.sleep(min(wait + 5, 600))
            clock = with_retry(self.t.get_clock, what="get clock")
        close_at = clock.next_close
        stop_at = run_stop_at(datetime.now(timezone.utc), minutes, close_at, job_started, job_limit)
        session_start = session_open(close_at)
        log.info("Scalping %s until %s | position %.1fx equity, max %d at once",
                 ",".join(CFG["symbols"]), min(stop_at, close_at), CFG["position_x"], CFG["max_positions"])
        self.adopt_positions()
        if force:
            self.force_entry(session_start)

        while True:
            now = datetime.now(timezone.utc)
            to_close = (close_at - now).total_seconds() / 60
            if to_close <= CFG["flatten_before_close_min"]:
                for s in list(self.trades):
                    self.close(s, "end of day - flat overnight", self.prices([s]).get(s, self.trades[s]["entry"]))
                log.info("Flat for the day.")
                break
            if now >= stop_at:
                # Hand over flat: never leave leveraged trades unwatched between GitHub runs.
                for s in list(self.trades):
                    self.close(s, "run time limit - handing over flat", self.prices([s]).get(s, self.trades[s]["entry"]))
                log.info("Run time limit reached, next run takes over.")
                break
            if nothing_left_today(len(self.trades), (now - session_start).total_seconds() / 60):
                log.info("Entry window over and flat - nothing left to do today, stopping early.")
                break
            try:
                self.step(now, session_start, to_close)
            except Exception as e:
                log.exception("loop error: %s", e)
            time.sleep(CFG["loop_seconds"])
        self.summary()

    def step(self, now, session_start, to_close):
        acct = self.t.get_account()
        equity, bp = float(acct.equity), float(acct.buying_power)
        # 1) manage open trades every loop
        if self.trades and not self.dry:
            self.stopped_out({p.symbol for p in self.t.get_all_positions()})
        px = self.prices(self.trades)
        bars = None
        for s, tr in list(self.trades.items()):
            p = px.get(s)
            if not p:
                continue
            why = manage(tr, p, now)
            if not why and not self.dry and not tr.get("stop_order"):
                self.place_stop(s)
            if not why:
                self.move_stop(s)
            if not why and CFG["momentum_exit"]:
                bars = bars or self.bars(session_start)
                if s in bars and momentum_dead(bars[s]):
                    why = "momentum faded (EMA9<EMA21, below VWAP)"
            if why:
                self.close(s, why, p)
        # 2) look for new entries
        day_pnl = equity / self.day_start_equity - 1
        if day_pnl <= -CFG["daily_stop_pct"]:
            return
        since_open = (now - session_start).total_seconds() / 60
        if since_open < CFG["skip_open_min"] or since_open > CFG["entry_window_min"] \
                or to_close < CFG["no_new_before_close_min"]:
            return
        if len(self.trades) >= CFG["max_positions"]:
            return
        bars = bars or self.bars(session_start)
        if now.minute % 5 == 0 and now.second < CFG["loop_seconds"]:
            parts = []
            for s, df in bars.items():
                if len(df) > 21:
                    ind = indicators(df)
                    c = df["close"].iloc[-1]
                    parts.append(f"{s} {c:.2f} {'>' if c > ind['vwap'].iloc[-1] else '<'}VWAP "
                                 f"{'up' if ind['ema9'].iloc[-1] > ind['ema21'].iloc[-1] else 'down'}")
            log.info("watching (equity $%s, day %+.2f%%): %s", f"{equity:,.0f}", day_pnl * 100, " | ".join(parts))
        cands = sorted(((entry_signal(df), s) for s, df in bars.items()
                        if s not in self.trades and self.cooldown.get(s, now) <= now), reverse=True)
        for score, s in cands:
            if score <= 0 or len(self.trades) >= CFG["max_positions"]:
                break
            price = float(bars[s]["close"].iloc[-1])
            qty = size(equity, bp, price, len(self.trades))
            if qty < 1:
                break
            try:
                fill, qty = self.order(s, qty, OrderSide.BUY)
            except Exception as e:
                log.error("ENTRY failed %s: %s", s, str(e)[:200])
                break
            fill = fill or price
            self.open_trade(s, fill, qty, now)
            bp -= qty * fill
            log.info("ENTRY %-5s %d @ %.2f (= $%s, %.1fx equity) vol x%.1f | stop %.2f target %.2f",
                     s, qty, fill, f"{qty*fill:,.0f}", qty * fill / equity, score,
                     self.trades[s]["stop"], self.trades[s]["target"])
            self.record({"ts": now.isoformat(timespec="seconds"), "symbol": s, "side": "buy", "qty": qty,
                         "entry": fill, "signal_volume_x": round(score, 2)})

    def summary(self):
        a = self.t.get_account()
        eq, last = float(a.equity), float(a.last_equity)
        today = datetime.now(timezone.utc).date().isoformat()
        rows = []
        if os.path.exists(TRADES):
            rows = [json.loads(l) for l in open(TRADES) if l.startswith('{"ts": "' + today)]
        exits = [r for r in rows if r["side"] == "sell" and "pnl" in r]
        wins = [r for r in exits if r["pnl"] > 0]
        log.info("SUMMARY today: account %+.2f (%+.2f%%) | %d trades closed, %d wins, %d losses, P/L %+.2f",
                 eq - last, (eq / last - 1) * 100, len(exits), len(wins), len(exits) - len(wins),
                 sum(r["pnl"] for r in exits))


def run_stop_at(now, minutes, close_at, job_started=None, job_limit=None):
    """When this run hands over flat: N minutes after it starts scalping (or the close), but never
    later than job_limit minutes after the job started - an early run that waited for the open
    must not hit GitHub's 6h job timeout with a position open (added 2026-12-02, earlier run 1)."""
    stop_at = now + timedelta(minutes=minutes) if minutes else close_at
    if job_started is not None and job_limit:
        stop_at = min(stop_at, job_started + timedelta(minutes=job_limit))
    return stop_at


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, help="stop after N minutes (GitHub jobs max out at 6h)")
    ap.add_argument("--job-limit", type=float, help="hand over flat at the latest N minutes after the job started")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force-trade", action="store_true", help="take the best trade available right away")
    args = ap.parse_args()
    Scalper(dry_run=args.dry_run).run(args.minutes, force=args.force_trade, job_limit=args.job_limit)
