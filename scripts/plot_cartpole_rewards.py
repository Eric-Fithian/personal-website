"""Plot evaluation reward during training against the deployed policy, in total and per condition."""

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

RUNS = pathlib.Path("artifacts/cartpole_runs")
STYLES = {
    "shac_warmstart": ("SHAC, started from previous policy", "#a4243b", "-"),
    "shac_scratch": ("SHAC, from scratch", "#2f6f73", "--"),
    "ppo_scratch": ("PPO, from scratch (stopped)", "#b08d57", "-."),
    "fast_spin_horizon_128": ("Continued with fast spins, 128-step horizon (live)", "#4a5a6a", ":"),
}
TITLES = {
    "training_distribution": "Training distribution", "short_track_wind": "Short track, wind", "site_track_wind": "Site track, wind",
    "long_track_wind": "Long track, wind", "strongest_wind": "Strongest wind", "site_no_wind": "Site, hanging start",
    "site_page_load": "Site, page load", "site_after_throw": "Site, after a throw",
}


def main():
    # Inter from https://github.com/google/fonts/tree/main/ofl/inter; it is not installed system-wide.
    font_manager.fontManager.addfont(RUNS / "fonts/Inter.ttf")
    font_manager.findfont("Inter", fallback_to_default=False)
    plt.rcParams.update({"font.family": "Inter", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    curves = {name: [json.loads(line) for line in (RUNS / name / "metrics.jsonl").open()] for name in STYLES if (RUNS / name / "metrics.jsonl").exists()}
    deployed = curves["shac_warmstart"][0]

    figure = plt.figure(figsize=(11, 8.5), layout="constrained")
    grid = figure.add_gridspec(3, 4, height_ratios=[1.6, 1, 1])
    draw(figure.add_subplot(grid[0, :]), curves, deployed, "mean_over_conditions", "Mean over the 8 conditions", 1.6)
    first = None
    for i, (key, title) in enumerate(TITLES.items()):
        first = axis = figure.add_subplot(grid[1 + i // 4, i % 4], sharey=first)
        draw(axis, curves, deployed, key, title, 1.2)
    handles, labels = figure.axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False)
    figure.supxlabel("Training iteration (65,536 environment steps for SHAC, 131,072 for the 128-step run, 262,144 for PPO)", fontsize=9)
    figure.supylabel("Evaluation reward per episode (max 1800)", fontsize=9)
    figure.savefig(RUNS / "reward_curves.png", dpi=170)


def draw(axis, curves, deployed, key, title, width):
    axis.axhline(deployed[key], color="black", linewidth=1, linestyle=(0, (1, 2)), label="Previous policy")
    for name, rows in curves.items():
        label, color, style = STYLES[name]
        axis.plot([r["iteration"] for r in rows], [r[key] for r in rows], color=color, linestyle=style, linewidth=width, label=label)
    axis.set_title(title, fontsize=9, loc="left")
    axis.set_ylim(0, 1800)


if __name__ == "__main__":
    main()
