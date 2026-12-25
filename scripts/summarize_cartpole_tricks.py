"""Print reward/landing-rate curves and the latest per-trick results of trick training runs."""

import json
import pathlib
import sys


def main():
    for name in sys.argv[1:]:
        rows = [json.loads(line) for line in (pathlib.Path("artifacts/cartpole_runs") / name / "metrics.jsonl").open()]
        best = max(rows, key=lambda r: r["reward"])
        print(f"{name}: iteration {rows[-1]['iteration']}, {rows[-1]['seconds']:.0f}s, best at {best['iteration']}")
        print("  reward/landed " + " ".join(f"{r['reward']:.2f}/{r['landed']:.2f}" for r in rows[:: max(1, len(rows) // 12)]))
        print("  best " + " ".join(f"{k}={v['landed']:.0%},{v['seconds']:.1f}s" for k, v in best["tricks"].items()))


if __name__ == "__main__":
    main()
