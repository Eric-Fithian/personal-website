"""Score exported policy JSON files with the original training environment and reward."""

import argparse
import json
import math
import multiprocessing
import pathlib

import numpy
from tqdm import tqdm

import train_cartpole_ppo as task

SITE = {"_track_half_length": 2.4, "_wind_pole_coupling": 0.9, "_click_wind_force": 15.0}
CONDITIONS = {
    "training_distribution": {"fixed": {}, "wind": True, "start": "hanging", "spin_guard": False},
    "short_track_wind": {"fixed": {**SITE, "_track_half_length": 1.2}, "wind": True, "start": "hanging", "spin_guard": False},
    "site_track_wind": {"fixed": SITE, "wind": True, "start": "hanging", "spin_guard": False},
    "long_track_wind": {"fixed": {**SITE, "_track_half_length": 4.8}, "wind": True, "start": "hanging", "spin_guard": False},
    "strongest_wind": {"fixed": {**SITE, "_wind_pole_coupling": 1.2, "_click_wind_force": 25.0}, "wind": True, "start": "hanging", "spin_guard": False},
    "site_no_wind": {"fixed": SITE, "wind": False, "start": "hanging", "spin_guard": True},
    "site_page_load": {"fixed": SITE, "wind": False, "start": "random_angle", "spin_guard": True},
    "site_after_throw": {"fixed": SITE, "wind": False, "start": "thrown", "spin_guard": True},
    "site_after_throw_no_cutoff": {"fixed": SITE, "wind": False, "start": "thrown", "spin_guard": False},
}
SEED_OFFSETS = {"validation": 1_000_000, "test": 2_000_000}
# The site used to switch the policy off while Jared spun too fast; kept so old and new scores stay comparable.
SPIN_CUTOFF = 21.0
SPIN_RESUME = 12.0
SMALL_IMPULSE_HZ = task.POISSON_SMALL_IMPULSE_HZ
LARGE_IMPULSE_HZ = task.POISSON_LARGE_IMPULSE_HZ


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("policies", nargs="+", type=pathlib.Path)
    parser.add_argument("--split", choices=SEED_OFFSETS, default="validation")
    parser.add_argument("--episodes", type=int, default=256)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out", type=pathlib.Path)
    args = parser.parse_args()

    results = {str(path): evaluate(path, args.split, args.episodes, args.workers) for path in args.policies}
    print_table(results)
    if args.out:
        args.out.write_text(json.dumps({"split": args.split, "episodes": args.episodes, "results": results}, indent=2))


def evaluate(path, split, episodes, workers):
    jobs = [(name, SEED_OFFSETS[split] + i) for name in CONDITIONS for i in range(episodes)]
    with multiprocessing.get_context("spawn").Pool(workers, initializer=load_policy, initargs=(path,)) as pool:
        rows = list(tqdm(pool.imap(run_episode, jobs, chunksize=8), total=len(jobs), desc=f"[eval] {path.name}", unit="episode"))
    summary = {}
    for name in CONDITIONS:
        returns, falls, settled = numpy.array([row[1:] for row in rows if row[0] == name]).T
        summary[name] = {
            "mean": returns.mean(),
            "sem": returns.std(ddof=1) / math.sqrt(len(returns)),
            "p5": numpy.percentile(returns, 5),
            "min": returns.min(),
            "wall_terminated": falls.mean(),
            "upright_at_end": settled.mean(),
        }
    return summary


def load_policy(path):
    global WEIGHTS
    WEIGHTS = {key: numpy.array(value) for key, value in json.loads(path.read_text()).items()}


def run_episode(job):
    name, seed = job
    condition = CONDITIONS[name]
    task.POISSON_SMALL_IMPULSE_HZ = SMALL_IMPULSE_HZ if condition["wind"] else 0.0
    task.POISSON_LARGE_IMPULSE_HZ = LARGE_IMPULSE_HZ if condition["wind"] else 0.0
    env = task.WebsiteCartPoleEnv(seed=seed)
    env.reset(seed=seed)
    for key, value in condition["fixed"].items():
        setattr(env, key, value)
    start_rng = numpy.random.default_rng([seed, 1])
    if condition["start"] == "random_angle":
        env._x, env._x_dot, env._theta_dot = 0.0, 0.0, 0.0
        env._theta = start_rng.uniform(-math.pi, math.pi)
    elif condition["start"] == "thrown":
        env._x = start_rng.uniform(-2.2, 2.2)
        env._x_dot = start_rng.uniform(-1.8, 1.8)
        env._theta = start_rng.uniform(-math.pi, math.pi)
        env._theta_dot = start_rng.uniform(-30.0, 30.0)

    observation = env._get_obs()
    total, spun_out, terminated, truncated = 0.0, False, False, False
    while not (terminated or truncated):
        if condition["spin_guard"]:
            spin = abs(env._theta_dot)
            spun_out = spin >= SPIN_CUTOFF or (spun_out and spin >= SPIN_RESUME)
        action = 0.0 if spun_out else policy_action(observation)
        observation, reward, terminated, truncated, _ = env.step([action])
        total += reward
    return name, total, terminated, math.cos(env._theta) > 0.95


def policy_action(observation):
    hidden = numpy.tanh(WEIGHTS["w1"] @ observation + WEIGHTS["b1"])
    hidden = numpy.tanh(WEIGHTS["w2"] @ hidden + WEIGHTS["b2"])
    return math.tanh((WEIGHTS["w3"] @ hidden + WEIGHTS["b3"])[0])


def print_table(results):
    print(f"{'condition':24}" + "".join(f"{pathlib.Path(p).parent.name + '/' + pathlib.Path(p).stem:>42}" for p in results))
    for name in CONDITIONS:
        cells = [r[name] for r in results.values()]
        print(f"{name:24}" + "".join(
            f"{c['mean']:9.1f} ±{c['sem']:5.1f} p5={c['p5']:6.0f} wall={c['wall_terminated']:.2f} up={c['upright_at_end']:.2f}" for c in cells))


if __name__ == "__main__":
    main()
