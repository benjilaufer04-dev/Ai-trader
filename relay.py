"""Relay: start the scalper even when GitHub skips its schedule.

2026-12-08..12-10 GitHub fired none of the scheduled runs during the session (they came 10-14h late,
at night, with the market closed). Manual dispatches start within seconds, so relay.yml keeps one
workflow alive that sleeps in hops (< GitHub's 6h job limit) and dispatches the scalper (run 1) at
08:00 ET on weekdays. Run 1 then starts run 2 itself (scalper.yml). The cron schedules stay as backup;
extra runs are harmless (one scalper at a time, concurrency group "scalper").

Usage: python relay.py --ran-today N   -> prints "start <seconds>" or "hop <seconds>"
"""
import argparse
from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
START = time(8, 0)       # dispatch run 1 (scalper.py waits up to 3h for the 9:30 open)
LATEST = time(10, 30)    # a relay that wakes later than this leaves today alone
HOP_MIN = 330            # one relay job sleeps at most this long, then hands over to the next


def next_start(now, ran_today):
    """When the relay should dispatch scalper run 1 next (ET datetime)."""
    now = now.astimezone(ET)
    if now.weekday() < 5 and not ran_today and now.time() < LATEST:
        return max(now, datetime.combine(now.date(), START, ET))
    d = now.date() + timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return datetime.combine(d, START, ET)


def plan(now, ran_today, hop_min=HOP_MIN):
    """('start', seconds to sleep first) or ('hop', seconds to sleep, then re-dispatch the relay)."""
    wait = (next_start(now, ran_today) - now.astimezone(ET)).total_seconds()
    if wait > hop_min * 60:
        return "hop", hop_min * 60
    return "start", max(0, int(wait))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ran-today", type=int, default=0, help="scalper runs created today since 07:30 ET")
    a = ap.parse_args()
    action, secs = plan(datetime.now(timezone.utc), a.ran_today > 0)
    print(action, int(secs))
