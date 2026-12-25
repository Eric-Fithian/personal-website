"""Train the website cart-pole policy by backpropagating the unchanged reward through the simulator (SHAC)."""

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
from train_cartpole_jax_ppo import evaluate, guard, init_mlp, load_actor, mlp, reset_mixed, save, values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--n-envs", type=int, default=1024)
    parser.add_argument("--horizon", type=int, default=64)
    parser.add_argument("--actor-lr", type=float, default=1e-3)
    parser.add_argument("--critic-lr", type=float, default=1e-3)
    parser.add_argument("--critic-epochs", type=int, default=4)
    parser.add_argument("--critic-minibatches", type=int, default=4)
    parser.add_argument("--target-decay", type=float, default=0.9)
    parser.add_argument("--gamma", type=float, default=0.9985)
    parser.add_argument("--td-lambda", type=float, default=0.97)
    parser.add_argument("--init-std", type=float, default=0.3)
    parser.add_argument("--final-std", type=float, default=0.02)
    parser.add_argument("--task-start-fraction", type=float, default=0.6)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--init-policy", type=pathlib.Path)
    parser.add_argument("--init-checkpoint", type=pathlib.Path, help="Actor and critic to continue from; needs the same gamma.")
    parser.add_argument("--no-spin-cutoff", action="store_true", help="Keep the policy active at any spin speed.")
    parser.add_argument("--max-spin", type=float, default=25.0)
    args = parser.parse_args()

    out = pathlib.Path("artifacts/cartpole_runs") / args.run
    out.mkdir(parents=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    config = {k: str(v) if isinstance(v, pathlib.Path) else v for k, v in vars(args).items()} | {"commit": commit, "algorithm": "shac"}
    (out / "config.json").write_text(json.dumps(config, indent=2))

    key = jax.random.key(args.seed)
    key, k_actor, k_critic, k_reset, k_step = jax.random.split(key, 5)
    actor = load_actor(args.init_policy) if args.init_policy else init_mlp(k_actor, [7, 256, 256, 1], 0.01)
    critic = init_mlp(k_critic, [15, 256, 256, 1], 1.0)
    if args.init_checkpoint:
        loaded = pickle.loads(args.init_checkpoint.read_bytes())
        assert loaded["meta"]["config"]["gamma"] == args.gamma
        actor, critic = jax.tree.map(jnp.asarray, (loaded["params"]["actor"], loaded["params"]["critic"]))
    params = {"actor": actor, "critic": critic, "target": critic}
    actor_opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(optax.cosine_decay_schedule(args.actor_lr, args.iterations, 0.01), b1=0.7, b2=0.95))
    critic_opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(
        optax.cosine_decay_schedule(args.critic_lr, args.iterations * args.critic_epochs * args.critic_minibatches, 0.05)))
    opts = (actor_opt.init(actor), critic_opt.init(critic))
    state = reset_mixed(k_reset, args.n_envs, args.task_start_fraction, args.max_spin)
    state = state._replace(step=jnp.floor(env.uniform(k_step, args.n_envs, 0, task.MAX_STEPS_PER_EPISODE)))

    train = jax.jit(functools.partial(train_iteration, args, actor_opt, critic_opt))
    best, started = -numpy.inf, time.time()
    with (out / "metrics.jsonl").open("w") as log:
        for i in tqdm(range(args.iterations + 1), desc=f"[train] {args.run} SHAC iterations", unit="iteration", mininterval=10):
            if i % args.eval_every == 0:
                scores = {k: float(v) for k, v in evaluate(params["actor"]).items()}
                condition_mean = float(numpy.mean(list(scores.values())))
                scores["site_after_throw_no_cutoff"] = float(evaluate(params["actor"], cutoff=False)["site_after_throw"])
                score = float(numpy.mean(list(scores.values()))) if args.no_spin_cutoff else condition_mean
                log.write(json.dumps({"iteration": i, "env_steps": i * args.n_envs * args.horizon, "seconds": time.time() - started,
                                      "mean_over_conditions": condition_mean, "selection_score": score, **scores} | ({k: float(v) for k, v in info.items()} if i else {})) + "\n")
                log.flush()
                meta = {"iteration": i, "metric": "selection_score", "value": score, "scores": scores, "config": config}
                save(out, "latest", params, meta, {"opt_state": opts, "env_state": state, "key": jax.random.key_data(key)})
                if score > best:
                    best = score
                    save(out, "best", params, meta, {})
            if i < args.iterations:
                key, k = jax.random.split(key)
                std = args.init_std * (args.final_std / args.init_std) ** (i / args.iterations)
                params, opts, state, info = train(params, opts, state, k, std)
                assert jnp.isfinite(info["value_loss"]) and jnp.isfinite(info["actor_grad_norm"]), f"non-finite at iteration {i}"
    print(f"best selection score {best:.1f}")


def train_iteration(args, actor_opt, critic_opt, params, opts, state, key, std):
    k_roll, k_update = jax.random.split(key)
    actor_state, critic_state = opts
    reward_scale = 1.0 - args.gamma

    def rollout(actor):
        def act(carry, k):
            s, discount, objective = carry
            k_noise, k_wind, k_reset = jax.random.split(k, 3)
            critic_in = jnp.concatenate([env.observe(s), env.privileged(s)], axis=-1)
            raw = mlp(actor, critic_in[:, :7]) + std * jax.random.normal(k_noise, s.x.shape)
            new, reward, terminated = env.step(s, guard(s, jnp.tanh(raw), not args.no_spin_cutoff), *env.sample_wind(k_wind, s))
            reward = reward * reward_scale
            done = terminated | (new.step >= task.MAX_STEPS_PER_EPISODE)
            fresh = reset_mixed(k_reset, args.n_envs, args.task_start_fraction, args.max_spin)
            following = jax.tree.map(lambda a, b: jnp.where(done, a, b), fresh, new)
            carry = (following, jnp.where(done, 1.0, discount * args.gamma), objective + discount * reward)
            return carry, (critic_in, reward, done)

        start = (state, jnp.ones(args.n_envs), jnp.zeros(args.n_envs))
        (final, discount, objective), data = jax.lax.scan(act, start, jax.random.split(k_roll, args.horizon))
        last_value = values(params["target"], final)
        return -(objective + discount * last_value).mean() / (reward_scale * args.horizon), (final, last_value, data)

    (_, (state, last_value, (inputs, reward, done))), grads = jax.value_and_grad(rollout, has_aux=True)(params["actor"])
    delta, actor_state = actor_opt.update(grads, actor_state)
    actor = optax.apply_updates(params["actor"], delta)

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
    info = {"value_loss": losses.mean(), "explained_variance": 1 - jnp.var(y - value.reshape(-1)) / jnp.var(y), "actor_grad_norm": optax.global_norm(grads)}
    return {"actor": actor, "critic": critic, "target": target}, (actor_state, critic_state), state, info


if __name__ == "__main__":
    main()
