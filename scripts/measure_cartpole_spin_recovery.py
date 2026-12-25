"""Seconds until Jared is upright for good after throws of different spin speeds, with the site's rules (no episode end)."""

import argparse
import pathlib

import jax
import jax.numpy as jnp
import numpy

import cartpole_jax_env as env
import train_cartpole_ppo as task
from train_cartpole_jax_ppo import load_actor, mlp

THROWS = 512
SECONDS = 60
SPINS = [(0, 6), (6, 12), (12, 21), (21, 25), (25, 30)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("policies", nargs="+", type=pathlib.Path)
    args = parser.parse_args()
    for path in args.policies:
        for cutoff in (True, False):
            print(f"{path}, spin cutoff {'on' if cutoff else 'off'}")
            for low, high in SPINS:
                recovered_at = numpy.asarray(recover(load_actor(path), cutoff, low, high))
                ok = recovered_at < SECONDS
                times = f"median {numpy.median(recovered_at[ok]):5.1f}s, p95 {numpy.percentile(recovered_at[ok], 95):5.1f}s" if ok.any() else "never"
                print(f"  {low:2}-{high:2} rad/s: recovered {ok.mean():6.1%}, {times}")


@jax.jit
def recover(actor, cutoff, low, high):
    k = jax.random.split(jax.random.key(777), 6)
    s = env.reset_task(k[0], THROWS)
    sign = jnp.where(jax.random.bernoulli(k[5], 0.5, (THROWS,)), 1.0, -1.0)
    s = s._replace(
        x=env.uniform(k[1], THROWS, -2.4, 2.4), x_dot=env.uniform(k[2], THROWS, -1.8, 1.8),
        theta=env.uniform(k[3], THROWS, -jnp.pi, jnp.pi), theta_dot=sign * env.uniform(k[4], THROWS, low, high),
        track=jnp.full(THROWS, 2.4), wind_on=jnp.zeros(THROWS),
    )
    s = s._replace(spun_out=jnp.abs(s.theta_dot) >= env.SPIN_CUTOFF)
    calm = jnp.zeros(THROWS, bool), jnp.zeros(THROWS)

    def advance(carry, t):
        s, last_down = carry
        action = jnp.tanh(mlp(actor, env.observe(s)))
        s, _, _ = env.step(s, jnp.where(cutoff & s.spun_out, 0.0, action), *calm)
        return (s, jnp.where(jnp.cos(s.theta) < 0.9, (t + 1) * task.SIM_DT, last_down)), None

    (_, last_down), _ = jax.lax.scan(advance, (s, jnp.zeros(THROWS)), jnp.arange(SECONDS * 120))
    return last_down


if __name__ == "__main__":
    main()
