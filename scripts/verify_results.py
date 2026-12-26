"""Check the released KGC-ABM task records without an API key or third-party dependencies."""
import csv
import hashlib
import math
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results"
EXCLUDED = {"delegated", "superseded", "pending_future", "future", "cancelled"}


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def boolval(value) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "y", "passed", "pass", "ok"}


def date(value):
    try:
        return datetime.fromisoformat(str(value).strip()[:19])
    except (ValueError, TypeError):
        return None


def day8(row) -> bool:
    try:
        if int(float(row.get("day") or "")) == 8:
            return True
    except ValueError:
        pass
    return any(str(row.get(k) or "").startswith("2026-05-11") for k in
               ("completed_at", "failed_at", "created_at", "latest_finish", "deadline_time"))


def score(rows):
    exclusions = Counter()
    scored = []
    for row in rows:
        status = str(row.get("status") or "").strip().lower()
        superseded = str(row.get("superseded_by_task_id") or "").strip().lower()
        if status in EXCLUDED:
            exclusions[status] += 1
        elif superseded not in {"", "none", "nan", "null"}:
            exclusions["superseded_by_task_id"] += 1
        else:
            scored.append(row)
    completed = 0
    late_count = early_count = clipped = 0
    slacks = []
    bad = []
    statuses = Counter()
    for row in scored:
        status = str(row.get("status") or "").strip().lower()
        statuses[status] += 1
        try:
            lateness = float(row.get("lateness_minutes") or 0)
        except ValueError:
            lateness = 0
        latest = date(row.get("latest_finish") or row.get("deadline_time"))
        actual = date(row.get("completed_at"))
        late = boolval(row.get("is_late")) or lateness > 0 or bool(latest and actual and actual > latest)
        early = boolval(row.get("completed_before_earliest_start"))
        success = status == "completed" and not late and not early
        completed += int(success)
        late_count += int(status == "completed" and late)
        early_count += int(status == "completed" and early)
        if not success:
            bad.append({k: row.get(k, "") for k in ("agent_id", "task_id", "task_name", "task_type", "status", "failure_reason", "blocking_reason", "latest_finish", "completed_at", "lateness_minutes", "is_late", "completed_before_earliest_start")})
        earliest = date(row.get("earliest_start"))
        if earliest and latest and actual and latest > earliest:
            value = (latest - actual).total_seconds() / (latest - earliest).total_seconds()
            bounded = min(1.2, max(-0.5, value))
            clipped += int(value != bounded)
            slacks.append(bounded)
    return {"raw": len(rows), "excluded": sum(exclusions.values()), "exclusion_reasons": dict(exclusions),
            "eligible": len(scored), "completed": completed, "success_rate": completed / len(scored),
            "status_completed": statuses["completed"], "failed": statuses["failed"],
            "late_completed": late_count, "early_completed": early_count, "statuses": dict(statuses),
            "slack_n": len(slacks), "slack_mean": statistics.mean(slacks) if slacks else None,
            "slack_clipped": clipped, "slack_values": slacks, "non_success": bad,
            "non_success_types": dict(Counter(r["task_type"] for r in bad)),
            "eligible_agent_ids": sorted({r.get("agent_id", "") for r in scored})}



def main():
    if not DATA.exists():
        raise SystemExit("Download the combined KGC-ABM-24-72.zip from GitHub Releases first.")
    expected = {(str(n), str(i), s) for n, runs in [(24, 5), (72, 3)]
                for i in range(1, runs + 1) for s in ("baseline_7day", "day8_A", "day8_B", "day8_C")}
    metrics = rows(DATA / "run_level_metrics.csv")
    keys = [(r["population"], r["run"], r["stage"]) for r in metrics]
    check(len(keys) == 32 and set(keys) == expected, "Stage index mismatch")
    grouped = {}
    for (n, run, stage), ref in zip(keys, metrics):
        trace = DATA / f"agents_{n}/run_{int(run):03}/{stage}/traces/task_timing_trace.csv"
        check(hashlib.sha256(trace.read_bytes()).hexdigest() == ref["trace_sha256"], str(trace))
        tasks = rows(trace)
        if stage != "baseline_7day":
            tasks = [r for r in tasks if day8(r)]
        actual = score(tasks)
        for field in ("eligible", "completed", "raw", "excluded", "success_rate", "slack_n", "slack_mean"):
            check(math.isclose(float(ref[field]), actual[field], abs_tol=1e-10), f"{trace}: {field}")
        grouped.setdefault((n, stage), []).append(actual)
    agg = rows(DATA / "aggregate_metrics.csv")
    check(len(agg) == 8 and {(r["population"], r["stage"]) for r in agg} == set(grouped), "Aggregate index mismatch")
    for ref in agg:
        group = grouped[(ref["population"], ref["stage"])]
        check(len(group) == int(ref["n"]), "Run count mismatch")
        for field, scale, mean, sd in [("success_rate", 100, "success_rate_pct_mean", "success_rate_pct_SD"),
                                        ("slack_mean", 1, "slack_mean", "slack_SD")]:
            values = [r[field] * scale for r in group]
            for name, result in [(mean, statistics.mean(values)), (sd, statistics.stdev(values))]:
                check(math.isclose(float(ref[name]), result, abs_tol=1e-10), name)
    print("PASS: 32 task trace hashes, 32 stage scores, 8 aggregate rows (means and sample SDs).")


if __name__ == "__main__":
    main()
