"""Train the goal-conditioned policy Jared uses for tricks: full spins that land balanced, and dashes along the track."""

import argparse
import functools
import json
import math
import pathlib
import subprocess
import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy
import optax
from tqdm import tqdm

import cartpole_jax_env as env
import train_cartpole_ppo as task
from train_cartpole_jax_ppo import init_mlp, load_actor, mlp, save

TRACK = task.TRACK_HALF_LENGTH
MAX_TURNS = 3
MAX_DASH = 1.5
MEAN_GOAL_STEPS = 600
MEAN_EPISODE_STEPS = 2400
TRICK_SECONDS = 8
TRICKS = {f"spin_{turns:+d}": (turns, 0.0) for turns in (-3, -2, -1, 1, 2, 3)} | {"dash_left": (0, -MAX_DASH), "dash_right": (0, MAX_DASH)}


class TrickState(NamedTuple):
    cart: env.State
    goal_theta: jax.Array
    goal_x: jax.Array


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=2500)
    parser.add_argument("--n-envs", type=int, default=1024)
    parser.add_argument("--horizon", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=96)
    parser.add_argument("--actor-lr", type=float, default=1e-3)
    parser.add_argument("--critic-lr", type=float, default=1e-3)
    parser.add_argument("--critic-epochs", type=int, default=4)
    parser.add_argument("--critic-minibatches", type=int, default=4)
    parser.add_argument("--target-decay", type=float, default=0.9)
    parser.add_argument("--gamma", type=float, default=0.997)
    parser.add_argument("--td-lambda", type=float, default=0.97)
    parser.add_argument("--init-std", type=float, default=0.3)
    parser.add_argument("--final-std", type=float, default=0.02)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--init-policy", type=pathlib.Path, help="Balancing policy to start from; the goal inputs start at zero weight.")
    parser.add_argument("--critic-warmup", type=int, default=0, help="Iterations that train only the critic.")
    args = parser.parse_args()

    out = pathlib.Path("artifacts/cartpole_runs") / args.run
    out.mkdir(parents=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    config = {k: str(v) if isinstance(v, pathlib.Path) else v for k, v in vars(args).items()} | {"commit": commit, "algorithm": "shac"}
    (out / "config.json").write_text(json.dumps(config, indent=2))

    key, k_actor, k_critic, k_reset = jax.random.split(jax.random.key(args.seed), 4)
    actor = init_mlp(k_actor, [9, args.hidden, args.hidden, 1], 0.01)
    if args.init_policy:
        (w, b), *rest = load_actor(args.init_policy)
        actor = [(jnp.concatenate([w, jnp.zeros((2, w.shape[1]))]), b), *rest]
    critic = init_mlp(k_critic, [9, 256, 256, 1], 1.0)
    params = {"actor": actor, "critic": critic, "target": critic}
    actor_opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(optax.cosine_decay_schedule(args.actor_lr, args.iterations, 0.01), b1=0.7, b2=0.95))
    critic_opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(
        optax.cosine_decay_schedule(args.critic_lr, args.iterations * args.critic_epochs * args.critic_minibatches, 0.05)))
    opts = (actor_opt.init(actor), critic_opt.init(critic))
    state = reset(k_reset, args.n_envs)

    train = jax.jit(functools.partial(train_iteration, args, actor_opt, critic_opt))
    best, started = -numpy.inf, time.time()
    with (out / "metrics.jsonl").open("w") as log:
        for i in tqdm(range(args.iterations + 1), desc=f"[train] {args.run} SHAC iterations", unit="iteration", mininterval=10):
            if i % args.eval_every == 0:
                scores = {k: {m: float(v) for m, v in row.items()} for k, row in evaluate(params["actor"]).items()}
                score = float(numpy.mean([row["reward"] for row in scores.values()]))
                landed = float(numpy.mean([row["landed"] for row in scores.values()]))
                log.write(json.dumps({"iteration": i, "seconds": time.time() - started, "reward": score, "landed": landed, "tricks": scores}
                                     | ({k: float(v) for k, v in info.items()} if i else {})) + "\n")
                log.flush()
                meta = {"iteration": i, "metric": "mean trick reward", "value": score, "scores": scores, "config": config}
                save(out, "latest", params, meta, {"opt_state": opts, "env_state": state, "key": jax.random.key_data(key)})
                if score > best:
                    best = score
                    save(out, "best", params, meta, {})
            if i < args.iterations:
                key, k = jax.random.split(key)
                std = args.init_std * (args.final_std / args.init_std) ** (i / args.iterations)
                params, opts, state, info = train(params, opts, state, k, std, i >= args.critic_warmup)
                assert jnp.isfinite(info["value_loss"]) and jnp.isfinite(info["actor_grad_norm"]), f"non-finite at iteration {i}"
    print(f"best mean trick reward {best:.4f}")


def observe(s):
    turns_left = jnp.clip((s.goal_theta - s.cart.theta) / (2 * jnp.pi), -MAX_TURNS - 0.5, MAX_TURNS + 0.5)
    return jnp.concatenate([env.observe(s.cart), jnp.stack([turns_left, s.goal_x / TRACK], axis=-1)], axis=-1)


def trick_reward(s, action):
    """High only when the requested turns are done, the pole is balanced and the cart is at its goal, clear of the walls."""
    error = s.cart.theta - s.goal_theta
    return (
        (0.8 / (1.0 + (error / 0.4) ** 2) + 0.2 / (1.0 + (error / 4.0) ** 2))
        * (0.3 + 0.7 / (1.0 + ((s.cart.x - s.goal_x) / 0.4) ** 2))
        / (1.0 + (s.cart.theta_dot / 8.0) ** 2)
        / (1.0 + 0.3 * action**2)
        * jax.nn.sigmoid((TRACK - 0.25 - jnp.abs(s.cart.x)) / 0.08)
    )


def sample_goals(key, s):
    """Goals are relative to the nearest upright, so a new one can arrive at any moment."""
    k = jax.random.split(key, 4)
    n = s.cart.x.shape[0]
    turns = jax.random.randint(k[0], (n,), 1, MAX_TURNS + 1) * jnp.where(jax.random.bernoulli(k[1], 0.5, (n,)), 1, -1)
    kind = jax.random.uniform(k[2], (n,))
    upright = 2 * jnp.pi * jnp.round(s.cart.theta / (2 * jnp.pi))
    return s._replace(
        goal_theta=upright + 2 * jnp.pi * jnp.where(kind < 0.6, turns, 0),
        goal_x=jnp.where((kind >= 0.6) & (kind < 0.85), env.uniform(k[3], n, -MAX_DASH, MAX_DASH), 0.0),
    )


def reset(key, n):
    k = jax.random.split(key, 7)
    wild = jax.random.bernoulli(k[0], 0.3, (n,))
    cart = env.reset_task(k[1], n)
    cart = cart._replace(
        track=jnp.full(n, TRACK), wind_on=jnp.zeros(n),
        x=env.uniform(k[2], n, -1, 1) * jnp.where(wild, 2.0, 0.4), x_dot=env.uniform(k[3], n, -1, 1) * jnp.where(wild, 1.8, 0.2),
        theta=env.uniform(k[4], n, -1, 1) * jnp.where(wild, jnp.pi, 0.1), theta_dot=env.uniform(k[5], n, -1, 1) * jnp.where(wild, 12.0, 0.2),
    )
    return sample_goals(k[6], TrickState(cart, jnp.zeros(n), jnp.zeros(n)))


def move(s, action):
    calm = jnp.zeros(s.cart.x.shape, bool), jnp.zeros(s.cart.x.shape)
    new = s._replace(cart=env.step(s.cart, action, *calm)[0])
    return new, trick_reward(new, action), new.cart.wall_hits > 0


def select(mask, a, b):
    return jax.tree.map(lambda x, y: jnp.where(mask, x, y), a, b)


def train_iteration(args, actor_opt, critic_opt, params, opts, state, key, std, train_actor):
    k_roll, k_update = jax.random.split(key)
    actor_state, critic_state = opts
    reward_scale = 1.0 - args.gamma

    def rollout(actor):
        def act(carry, k):
            s, discount, objective = carry
            k_noise, k_goal, k_when, k_end, k_reset = jax.random.split(k, 5)
            obs = observe(s)
            n = args.n_envs
            new, reward, crashed = move(s, jnp.tanh(mlp(actor, obs) + std * jax.random.normal(k_noise, (n,))))
            reward = reward * reward_scale
            new = select(jax.random.bernoulli(k_when, 1 / MEAN_GOAL_STEPS, (n,)), sample_goals(k_goal, new), new)
            done = crashed | jax.random.bernoulli(k_end, 1 / MEAN_EPISODE_STEPS, (n,))
            carry = (select(done, reset(k_reset, n), new), jnp.where(done, 1.0, discount * args.gamma), objective + discount * reward)
            return carry, (obs, reward, done)

        start = (state, jnp.ones(args.n_envs), jnp.zeros(args.n_envs))
        (final, discount, objective), data = jax.lax.scan(act, start, jax.random.split(k_roll, args.horizon))
        last_value = mlp(params["target"], observe(final))
        return -(objective + discount * last_value).mean() / (reward_scale * args.horizon), (final, last_value, data)

    (_, (state, last_value, (inputs, reward, done))), grads = jax.value_and_grad(rollout, has_aux=True)(params["actor"])
    delta, new_actor_state = actor_opt.update(grads, actor_state)
    actor = select(train_actor, optax.apply_updates(params["actor"], delta), params["actor"])
    actor_state = select(train_actor, new_actor_state, actor_state)
    value = mlp(params["target"], inputs)

    def backward(carry, xs):
        target, next_value = carry
        r, d, v = xs
        target = r + args.gamma * (1.0 - d) * ((1 - args.td_lambda) * next_value + args.td_lambda * target)
        return (target, v), target

    _, targets = jax.lax.scan(backward, (last_value, last_value), (reward, done, value), reverse=True)
    x, y = inputs.reshape(-1, inputs.shape[-1]), targets.reshape(-1)

    def update(carry, index):
        p, o = carry
        loss, g = jax.value_and_grad(lambda q: jnp.mean((mlp(q, x[index]) - y[index]) ** 2))(p)
        d, o = critic_opt.update(g, o)
        return (optax.apply_updates(p, d), o), loss

    index = jax.vmap(lambda k: jax.random.permutation(k, x.shape[0]))(jax.random.split(k_update, args.critic_epochs))
    (critic, critic_state), losses = jax.lax.scan(update, (params["critic"], critic_state), index.reshape(args.critic_epochs * args.critic_minibatches, -1))
    target = optax.incremental_update(critic, params["target"], 1 - args.target_decay)
    info = {"value_loss": losses.mean(), "actor_grad_norm": optax.global_norm(grads)}
    return {"actor": actor, "critic": critic, "target": target}, (actor_state, critic_state), state, info


@jax.jit
def evaluate(actor):
    """Attempt every trick from a balanced start, without exploration noise."""
    n = 64
    results = {}
    for i, (name, (turns, goal_x)) in enumerate(TRICKS.items()):
        k = jax.random.split(jax.random.key(500 + i), 5)
        cart = env.reset_task(k[0], n)._replace(
            track=jnp.full(n, TRACK), wind_on=jnp.zeros(n), x=env.uniform(k[1], n, -0.3, 0.3), x_dot=env.uniform(k[2], n, -0.1, 0.1),
            theta=env.uniform(k[3], n, -0.05, 0.05), theta_dot=env.uniform(k[4], n, -0.1, 0.1))
        s = TrickState(cart, jnp.full(n, 2 * math.pi * turns), jnp.full(n, goal_x))

        def advance(carry, t):
            s, unsettled_until, total = carry
            s, reward, _ = move(s, jnp.tanh(mlp(actor, observe(s))))
            settled = (jnp.abs(s.cart.theta - s.goal_theta) < 0.15) & (jnp.abs(s.cart.theta_dot) < 1.0) & (jnp.abs(s.cart.x - s.goal_x) < 0.3)
            return (s, jnp.where(settled, unsettled_until, (t + 1) * task.SIM_DT), total + reward), None

        steps = TRICK_SECONDS * 120
        (s, seconds, total), _ = jax.lax.scan(advance, (s, jnp.zeros(n), jnp.zeros(n)), jnp.arange(steps))
        landed = (seconds < TRICK_SECONDS - 0.5) & (s.cart.wall_hits == 0)
        results[name] = {"landed": landed.mean(), "seconds": jnp.median(seconds), "reward": total.mean() / steps, "wall_hit": (s.cart.wall_hits > 0).mean()}
    return results


if __name__ == "__main__":
    main()
