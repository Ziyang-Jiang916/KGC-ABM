"""Run one KGC-ABM replicate. The default mode prints a plan without calling a model."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BRANCHES = ("A_route_disruption", "B_caregiver_unavailable", "C_public_claim_confirmation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agents", type=int, choices=[24, 72], default=24)
    parser.add_argument("--out", type=Path, required=True, help="New directory for this run")
    parser.add_argument("--execute", action="store_true", help="Run the model-backed simulation (may incur charges)")
    args = parser.parse_args()
    work = ROOT if args.agents == 24 else ROOT / "scale72"
    cfg = ("configs/formal_7day_llm_clean_schedule_v2_highbudget.yaml" if args.agents == 24
           else "configs/scale72/kgc_abm_72_7day.yaml")
    out = args.out.resolve()
    if out.is_relative_to((ROOT / "results").resolve()):
        parser.error("Choose a new directory outside the archived results.")
    if not (work / cfg).is_file():
        parser.error("Missing scenario configuration.")
    baseline = out / "baseline_7day"
    checkpoint = baseline / "checkpoints/checkpoint_day_07_end.json"
    common = [sys.executable, "-m", "kgc_abm.cli"]
    commands = [common + ["run", "--config", cfg, "--out", str(baseline), "--prompt-logging", "--audit-bundle"]]
    for letter, name in zip("ABC", BRANCHES):
        commands.append(common + ["run-day8-branches", "--base-checkpoint", str(checkpoint),
                                   "--config", cfg, "--out", str(out / ("day8_" + letter)),
                                   "--branches", name, "--prompt-logging", "--audit-bundle"])
    print(f"Working directory: {work}")
    for cmd in commands:
        print(subprocess.list2cmdline(cmd))
    if not args.execute:
        print("Plan only. Add --execute to run. API usage may incur charges.")
        return
    out.mkdir(parents=True, exist_ok=False)
    for i, cmd in enumerate(commands):
        if i and not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        subprocess.run(cmd, cwd=work, check=True)


if __name__ == "__main__":
    main()
