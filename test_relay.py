from datetime import datetime
from zoneinfo import ZoneInfo

from relay import next_start, plan

ET = ZoneInfo("America/New_York")


def et(*a):
    return datetime(*a, tzinfo=ET)


def test_relay_starts_scalper_at_8_et_next_weekday():
    assert next_start(et(2026, 12, 10, 17, 40), False) == et(2026, 12, 11, 8, 0)   # Thu evening -> Fri 8:00
    assert next_start(et(2026, 12, 11, 17, 0), False) == et(2026, 12, 14, 8, 0)    # Fri evening -> Mon
    assert next_start(et(2026, 12, 12, 9, 0), False) == et(2026, 12, 14, 8, 0)     # Saturday -> Mon


def test_relay_same_morning_unless_a_run_started():
    assert next_start(et(2026, 12, 11, 2, 0), False) == et(2026, 12, 11, 8, 0)
    assert next_start(et(2026, 12, 11, 9, 0), False) == et(2026, 12, 11, 9, 0)     # late: start now
    assert next_start(et(2026, 12, 11, 9, 0), True) == et(2026, 12, 14, 8, 0)      # already ran today
    assert next_start(et(2026, 12, 11, 11, 0), False) == et(2026, 12, 14, 8, 0)    # too late for today


def test_relay_hops_under_github_job_limit():
    assert plan(et(2026, 12, 10, 17, 40), False) == ("hop", 330 * 60)
    assert plan(et(2026, 12, 11, 4, 0), False) == ("start", 4 * 3600)
    assert plan(et(2026, 12, 11, 9, 0), False) == ("start", 0)


def test_workflows_chain_scalper_runs_safely():
    wf = open(".github/workflows/scalper.yml").read()
    assert "inputs.part != '2'" in wf                     # run 2 never starts another run (no loops)
    assert 'inputs[part]=2' in wf and "relay.yml/dispatches" in wf
    assert '"--minutes 270 --job-limit 340"' in wf        # relay run 1 hands over flat before the 6h limit
    assert 'PAPER: "true"' in wf
    rl = open(".github/workflows/relay.yml").read()
    assert "inputs[part]=1" in rl and "relay.yml/dispatches" in rl
    assert "group: relay" in rl
    t = int(rl.split("timeout-minutes:")[1].split()[0])
    import relay
    assert relay.HOP_MIN + 10 < t <= 355
