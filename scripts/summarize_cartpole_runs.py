"""Print the learning curve of each run from its metrics.jsonl."""

import json
import pathlib
import sys


def main():
    for name in sys.argv[1:]:
        rows = [json.loads(line) for line in (pathlib.Path("artifacts/cartpole_runs") / name / "metrics.jsonl").open()]
        best = max(rows, key=lambda r: r["mean_over_conditions"])
        print(f"{name}: iteration {rows[-1]['iteration']}, {rows[-1]['seconds']:.0f}s, best at {best['iteration']}")
        picked = rows[:: max(1, len(rows) // 12)]
        print("  curve " + " ".join(f"{r['mean_over_conditions']:.0f}" for r in picked) + f" | last {rows[-1]['mean_over_conditions']:.0f}")
        print("  best  " + " ".join(f"{k}={v:.0f}" for k, v in best.items() if k not in ("iteration", "env_steps", "seconds", "kl")))


if __name__ == "__main__":
    main()
