"""Train the website cart-pole policy with large-batch PPO on the unchanged reward and task."""

import argparse
import functools
import json
import pathlib
import pickle
import subprocess
import time

import jax
import jax.numpy as jnp
import numpy
import optax
from tqdm import tqdm

import cartpole_jax_env as env
import train_cartpole_ppo as task
from evaluate_cartpole_policy import CONDITIONS

FIELD_NAMES = {"_track_half_length": "track", "_wind_pole_coupling": "coupling", "_click_wind_force": "click"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=1500)
    parser.add_argument("--n-envs", type=int, default=4096)
    parser.add_argument("--horizon", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatches", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--gamma", type=float, default=0.9985)
    parser.add_argument("--gae-lambda", type=float, default=0.97)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--init-log-std", type=float, default=-0.5)
    parser.add_argument("--final-log-std", type=float, default=-2.0)
    parser.add_argument("--task-start-fraction", type=float, default=0.6)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--init-policy", type=pathlib.Path)
    args = parser.parse_args()

    out = pathlib.Path("artifacts/cartpole_runs") / args.run
    out.mkdir(parents=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    config = {k: str(v) if isinstance(v, pathlib.Path) else v for k, v in vars(args).items()} | {"commit": commit}
    (out / "config.json").write_text(json.dumps(config, indent=2))

    key = jax.random.key(args.seed)
    key, k_actor, k_critic, k_reset, k_step = jax.random.split(key, 5)
    actor = load_actor(args.init_policy) if args.init_policy else init_mlp(k_actor, [7, 256, 256, 1], 0.01)
    params = {"actor": actor, "critic": init_mlp(k_critic, [15, 256, 256, 1], 1.0)}
    updates = args.iterations * args.epochs * args.minibatches
    optimizer = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(optax.cosine_decay_schedule(args.lr, updates, 0.02), eps=1e-5))
    opt_state = optimizer.init(params)
    state = reset_mixed(k_reset, args.n_envs, args.task_start_fraction)
    state = state._replace(step=jnp.floor(env.uniform(k_step, args.n_envs, 0, task.MAX_STEPS_PER_EPISODE)))

    train = jax.jit(functools.partial(train_iteration, args, optimizer))
    best, started = -numpy.inf, time.time()
    with (out / "metrics.jsonl").open("w") as log:
        for i in tqdm(range(args.iterations + 1), desc=f"[train] {args.run} PPO iterations", unit="iteration", mininterval=10):
            if i % args.eval_every == 0:
                scores = {k: float(v) for k, v in evaluate(params["actor"]).items()}
                score = float(numpy.mean(list(scores.values())))
                log.write(json.dumps({"iteration": i, "env_steps": i * args.n_envs * args.horizon, "seconds": time.time() - started,
                                      "mean_over_conditions": score, **scores} | ({k: float(v) for k, v in info.items()} if i else {})) + "\n")
                log.flush()
                meta = {"iteration": i, "metric": "mean_over_conditions", "value": score, "scores": scores, "config": config}
                save(out, "latest", params, meta, {"opt_state": opt_state, "env_state": state, "key": jax.random.key_data(key)})
                if score > best:
                    best = score
                    save(out, "best", params, meta, {})
            if i < args.iterations:
                key, k = jax.random.split(key)
                log_std = args.init_log_std + (args.final_log_std - args.init_log_std) * i / args.iterations
                params, opt_state, state, info = train(params, opt_state, state, k, log_std)
                assert jnp.isfinite(info["value_loss"]), f"non-finite loss at iteration {i}"
    print(f"best mean over conditions {best:.1f}")


def init_mlp(key, sizes, final_scale):
    layers = []
    for i, (k, a, b) in enumerate(zip(jax.random.split(key, len(sizes) - 1), sizes[:-1], sizes[1:])):
        scale = final_scale if i == len(sizes) - 2 else 2**0.5
        layers.append((jax.nn.initializers.orthogonal(scale)(k, (a, b)), jnp.zeros(b)))
    return layers


def load_actor(path):
    payload = json.loads(path.read_text())
    return [(jnp.array(payload[f"w{i}"]).T, jnp.array(payload[f"b{i}"])) for i in (1, 2, 3)]


def mlp(layers, x):
    for w, b in layers[:-1]:
        x = jnp.tanh(x @ w + b)
    w, b = layers[-1]
    return (x @ w + b)[..., 0]


def values(critic, s):
    return mlp(critic, jnp.concatenate([env.observe(s), env.privileged(s)], axis=-1))


def reset_mixed(key, n, task_fraction, max_spin=25.0):
    """Task starts plus random poses, for exploration and for the poses visitors create on the site."""
    k = jax.random.split(key, 8)
    base = env.reset_task(k[0], n)
    fast = jax.random.bernoulli(k[1], 0.4, (n,))
    wide = base._replace(
        x=env.uniform(k[2], n, -1, 1) * base.track, x_dot=env.uniform(k[3], n, -1, 1) * task.MAX_SPEED,
        theta=env.uniform(k[4], n, -jnp.pi, jnp.pi), theta_dot=env.uniform(k[5], n, -1, 1) * jnp.where(fast, max_spin, 4.0),
        wind_on=jax.random.bernoulli(k[6], 0.5, (n,)).astype(jnp.float32),
    )
    use_task = jax.random.bernoulli(k[7], task_fraction, (n,))
    return jax.tree.map(lambda a, b: jnp.where(use_task, a, b), base, wide)


def guard(s, action, cutoff=True):
    return jnp.where(cutoff & s.spun_out & (s.wind_on == 0), 0.0, action)


def train_iteration(args, optimizer, params, opt_state, state, key, log_std):
    k_roll, k_update = jax.random.split(key)
    std = jnp.exp(log_std)
    scale = 1.0 - args.gamma

    def act(s, k):
        k_noise, k_wind, k_reset = jax.random.split(k, 3)
        obs = env.observe(s)
        noise = jax.random.normal(k_noise, s.x.shape)
        raw = mlp(params["actor"], obs) + std * noise
        new, reward, terminated = env.step(s, guard(s, jnp.tanh(raw)), *env.sample_wind(k_wind, s))
        done = terminated | (new.step >= task.MAX_STEPS_PER_EPISODE)
        fresh = reset_mixed(k_reset, args.n_envs, args.task_start_fraction)
        following = jax.tree.map(lambda a, b: jnp.where(done, a, b), fresh, new)
        critic_in = jnp.concatenate([obs, env.privileged(s)], axis=-1)
        return following, (critic_in, raw, -0.5 * noise**2, reward * scale, done, mlp(params["critic"], critic_in))

    state, (inputs, raw, logp, reward, done, value) = jax.lax.scan(act, state, jax.random.split(k_roll, args.horizon))

    def backward(carry, xs):
        advantage, next_value = carry
        r, d, v = xs
        alive = 1.0 - d
        delta = r + args.gamma * next_value * alive - v
        advantage = delta + args.gamma * args.gae_lambda * alive * advantage
        return (advantage, v), advantage

    _, advantage = jax.lax.scan(backward, (jnp.zeros(args.n_envs), values(params["critic"], state)), (reward, done, value), reverse=True)
    batch = jax.tree.map(lambda a: a.reshape(-1, *a.shape[2:]), (inputs, raw, logp, advantage, advantage + value))

    def loss_fn(p, b):
        x, u, old, adv, target = b
        new = -0.5 * ((u - mlp(p["actor"], x[:, :7])) / std) ** 2
        ratio = jnp.exp(new - old)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        policy_loss = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - args.clip, 1 + args.clip) * adv).mean()
        value_loss = jnp.mean((mlp(p["critic"], x) - target) ** 2)
        kl = jnp.mean(ratio - 1 - (new - old))
        return policy_loss + 5.0 * value_loss, {"value_loss": value_loss, "kl": kl}

    def update(carry, index):
        p, o = carry
        (_, info), grads = jax.value_and_grad(loss_fn, has_aux=True)(p, jax.tree.map(lambda a: a[index], batch))
        delta, o = optimizer.update(grads, o)
        return (optax.apply_updates(p, delta), o), info

    total = args.n_envs * args.horizon
    index = jax.vmap(lambda k: jax.random.permutation(k, total))(jax.random.split(k_update, args.epochs))
    (params, opt_state), info = jax.lax.scan(update, (params, opt_state), index.reshape(args.epochs * args.minibatches, -1))
    info = jax.tree.map(jnp.mean, info) | {"explained_variance": 1 - jnp.var(advantage) / jnp.var(advantage + value)}
    return params, opt_state, state, info


@jax.jit
def evaluate(actor, cutoff=True):
    """Noise-free policy, fixed evaluation episodes, same conditions as evaluate_cartpole_policy.py."""
    starts = []
    for i, condition in enumerate(CONDITIONS.values()):
        k = jax.random.split(jax.random.key(10_000 + i), 5)
        s = env.reset_task(k[0], 256)
        s = s._replace(wind_on=jnp.full(256, float(condition["wind"])),
                       **{FIELD_NAMES[name]: jnp.full(256, value) for name, value in condition["fixed"].items()})
        if condition["start"] == "random_angle":
            s = s._replace(x=0 * s.x, x_dot=0 * s.x, theta_dot=0 * s.x, theta=env.uniform(k[1], 256, -jnp.pi, jnp.pi))
        elif condition["start"] == "thrown":
            s = s._replace(x=env.uniform(k[1], 256, -2.2, 2.2), x_dot=env.uniform(k[2], 256, -1.8, 1.8),
                           theta=env.uniform(k[3], 256, -jnp.pi, jnp.pi), theta_dot=env.uniform(k[4], 256, -30, 30))
            s = s._replace(spun_out=jnp.abs(s.theta_dot) >= env.SPIN_CUTOFF)
        starts.append(s)
    state = jax.tree.map(lambda *a: jnp.concatenate(a), *starts)

    def advance(carry, k):
        s, alive, total = carry
        new, reward, terminated = env.step(s, guard(s, jnp.tanh(mlp(actor, env.observe(s))), cutoff), *env.sample_wind(k, s))
        return (new, alive * (1.0 - terminated), total + alive * reward), None

    n = state.x.shape[0]
    keys = jax.random.split(jax.random.key(20_000), task.MAX_STEPS_PER_EPISODE)
    (_, _, total), _ = jax.lax.scan(advance, (state, jnp.ones(n), jnp.zeros(n)), keys)
    return dict(zip(CONDITIONS, total.reshape(len(CONDITIONS), -1).mean(axis=1)))


def save(out, name, params, meta, extra):
    with (out / f"{name}.pkl").open("wb") as f:
        pickle.dump(jax.device_get({"params": params, "meta": meta, **extra}), f)
    payload = {}
    for i, (w, b) in enumerate(params["actor"], start=1):
        payload[f"w{i}"], payload[f"b{i}"] = numpy.asarray(w).T.tolist(), numpy.asarray(b).tolist()
    (out / f"{name}.json").write_text(json.dumps(payload, separators=(",", ":")))
    (out / f"{name}_meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
