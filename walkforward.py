"""Walk-forward test of the scalper AND its self-tuner over a long window (report only, never adopts).

Question (reviewer 12-23): the current settings lost in 8 of 13 months. Is that just the wrong
settings, or does the whole approach (rules + nightly re-tuning) have no edge?

How: every config in backtest.grid() (+ the current settings) is simulated day by day once. Then, month
by month, each method trades the NEXT month with settings chosen only from earlier days:
  A) FIXED   - the current live settings, never changed
  B) RETUNE  - the best grid setting on the previous TRAIN_MONTHS months (score_fn), every month
  C) GATED   - like the nightly tuner: tune on the first 2/3 of that window, switch only if the pick
               passes should_adopt() on the last 1/3 vs the incumbent; otherwise keep the incumbent
All P/L below is out-of-sample: no month is ever traded with settings that saw it.

Usage: python walkforward.py --days 250 [--train-months 2]
"""
import argparse
import json
import os
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

import backtest as bt

REPORT_DIR = os.path.join(os.getenv("MEMORY_DIR", "memory"), "backtests")
_BARS_BY_DAY = {}


def split_by_day(bars, days):
    want = set(days)
    out = {d: {} for d in days}
    for s, x in bars.items():
        for d, g in x.groupby("day"):
            if d in want:
                out[d][s] = g
    return out


def _sim_cfg(cfg):
    return {d: bt.simulate(b, [d], cfg) for d, b in _BARS_BY_DAY.items()}


def simulate_all(bars_by_day, cfgs, workers=None):
    """-> list (same order as cfgs) of {day: [trades]}."""
    global _BARS_BY_DAY
    _BARS_BY_DAY = bars_by_day
    if workers == 1:
        return [_sim_cfg(c) for c in cfgs]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_sim_cfg, cfgs, chunksize=4))


def months_of(days):
    m = OrderedDict()
    for d in days:
        m.setdefault(str(d)[:7], []).append(d)
    return m


def collect(per_day, days):
    return [t for d in days for t in per_day.get(d, [])]


def walk_forward(per_cfg, days, base_idx, train_months=2, score=bt.score_fn, adopt=bt.should_adopt):
    """per_cfg: list of {day: trades}; base_idx: index of the current settings.
    Returns {method: [(month, cfg_index, trades)]} for the months after the first train_months."""
    months = list(months_of(days).items())
    out = {"fixed": [], "retune": [], "gated": []}
    incumbent = base_idx
    for i in range(train_months, len(months)):
        name, mdays = months[i]
        window = [d for _, ds in months[i - train_months:i] for d in ds]
        # B) plain re-tune on the whole window
        best = max(range(len(per_cfg)), key=lambda k: score(bt.stats(collect(per_cfg[k], window), window)))
        # C) nightly-style: tune on first 2/3, must pass on last 1/3 vs incumbent
        cut = int(len(window) * 2 / 3)
        tr, te = window[:cut], window[cut:]
        pick = max(range(len(per_cfg)), key=lambda k: score(bt.stats(collect(per_cfg[k], tr), tr)))
        if pick != incumbent and adopt(bt.stats(collect(per_cfg[pick], tr), tr),
                                       bt.stats(collect(per_cfg[pick], te), te),
                                       bt.stats(collect(per_cfg[incumbent], te), te)):
            incumbent = pick
        for meth, k in (("fixed", base_idx), ("retune", best), ("gated", incumbent)):
            out[meth].append((name, k, collect(per_cfg[k], mdays)))
    return out


def summarize(rows):
    trades = [t for _, _, ts in rows for t in ts]
    s = bt.stats(trades, [m for m, _, _ in rows])
    good = sum(1 for _, _, ts in rows if sum(t["pnl"] for t in ts) > 0)
    return {"trades": s["trades"], "pnl": s["pnl"], "profit_factor": s["profit_factor"],
            "max_drawdown": s["max_drawdown"], "months_profitable": f"{good}/{len(rows)}"}


def has_edge(summ):
    """What would count as a real edge: profit, PF >= 1.3, and profitable in most months."""
    good, n = map(int, summ["months_profitable"].split("/"))
    return summ["pnl"] > 0 and summ["profit_factor"] >= 1.3 and n > 0 and good / n >= 0.6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=250)
    ap.add_argument("--train-months", type=int, default=2)
    a = ap.parse_args()

    base = bt.current_cfg()
    bars, days = bt.load_bars(base["symbols"], a.days)
    cfgs = [base] + list(bt.grid(base))
    per_cfg = simulate_all(split_by_day(bars, days), cfgs)
    wf = walk_forward(per_cfg, days, 0, a.train_months)
    summ = {m: summarize(r) for m, r in wf.items()}

    names = {"fixed": "A) FIXED current settings", "retune": "B) RETUNE every month (best on previous months)",
             "gated": "C) GATED re-tune (nightly rules: switch only if it passes on held-out days)"}
    lines = [f"# Scalper walk-forward {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC (report only)",
             f"{len(days)} trading days {days[0]}..{days[-1]}, symbols {','.join(bars)}, {len(cfgs)} settings; "
             f"each month traded with settings chosen on the previous {a.train_months} months only. "
             "Costs: 0.03% slippage per side.", "",
             "## Totals (all out-of-sample)"]
    for m in ("fixed", "retune", "gated"):
        s = summ[m]
        lines.append(f"- {names[m]}: {s['trades']} tr ${s['pnl']:+,.0f} PF {s['profit_factor']} "
                     f"DD ${s['max_drawdown']:,.0f}, {s['months_profitable']} months profitable"
                     f" -> {'EDGE' if has_edge(s) else 'no edge'}")
    lines += ["", "## Month by month", "| month | A fixed | B retune | C gated |", "|---|---|---|---|"]
    for i, (month, _, _) in enumerate(wf["fixed"]):
        cells = []
        for m in ("fixed", "retune", "gated"):
            _, k, ts = wf[m][i]
            cells.append(f"${sum(t['pnl'] for t in ts):+,.0f} ({len(ts)} tr{'' if k == 0 else f', set {k}'})")
        lines.append(f"| {month} | " + " | ".join(cells) + " |")
    lines += ["", "Setting numbers: 0 = current live settings, others = index in backtest.grid() (+1).", "",
              "## Verdict",
              ("At least one method shows an edge out-of-sample - worth a closer look before any live change."
               if any(has_edge(s) for s in summ.values()) else
               "No method has an edge out-of-sample: re-tuning does not rescue the scalper rules.")]
    os.makedirs(REPORT_DIR, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M")
    open(os.path.join(REPORT_DIR, f"walkforward_{stamp}.md"), "w").write("\n".join(lines) + "\n")
    json.dump({"summary": summ, "days": [str(days[0]), str(days[-1])]},
              open(os.path.join(REPORT_DIR, "walkforward_latest.json"), "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
