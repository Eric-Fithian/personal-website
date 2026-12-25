"""Batched JAX port of WebsiteCartPoleEnv; check_cartpole_jax_env.py verifies it against the original."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

import train_cartpole_ppo as task

SPIN_CUTOFF = 21.0
SPIN_RESUME = 12.0


class State(NamedTuple):
    x: jax.Array
    x_dot: jax.Array
    theta: jax.Array
    theta_dot: jax.Array
    wind: jax.Array
    wind_age: jax.Array
    step: jax.Array
    wall_hits: jax.Array
    track: jax.Array
    coupling: jax.Array
    click: jax.Array
    wind_on: jax.Array
    spun_out: jax.Array


def uniform(key, n, low, high):
    return jax.random.uniform(key, (n,), minval=low, maxval=high)


def reset_task(key, n):
    """The original reset distribution."""
    k = jax.random.split(key, 6)
    zeros = jnp.zeros(n)
    return State(
        x=uniform(k[0], n, -0.05, 0.05), x_dot=uniform(k[1], n, -0.05, 0.05),
        theta=jnp.full(n, jnp.pi), theta_dot=uniform(k[2], n, -0.08, 0.08),
        wind=zeros, wind_age=jnp.full(n, 1e6), step=zeros, wall_hits=zeros,
        track=uniform(k[3], n, task.TRACK_HALF_LENGTH_MIN, task.TRACK_HALF_LENGTH_MAX),
        coupling=uniform(k[4], n, task.WIND_POLE_COUPLING_MIN, task.WIND_POLE_COUPLING_MAX),
        click=uniform(k[5], n, task.CLICK_WIND_FORCE_MIN, task.CLICK_WIND_FORCE_MAX),
        wind_on=jnp.ones(n), spun_out=jnp.zeros(n, bool),
    )


def sample_wind(key, s):
    k = jax.random.split(key, 5)
    n = s.x.shape[0]
    sign = jnp.where(jax.random.bernoulli(k[0], 0.5, (n,)), 1.0, -1.0)
    large = jax.random.uniform(k[1], (n,)) < task.POISSON_LARGE_IMPULSE_HZ * task.SIM_DT * s.wind_on
    small = jax.random.uniform(k[2], (n,)) < task.POISSON_SMALL_IMPULSE_HZ * task.SIM_DT * s.wind_on
    magnitude = task.WIND_IMPULSE_GAIN * task.TYPICAL_MOUSE_VELOCITY_PX_MS * uniform(k[3], n, 0.3, 1.0)
    return large | small, sign * jnp.where(large, s.click, magnitude)


def step(s, action, gust, gust_force):
    a = jnp.clip(action, -1.0, 1.0)
    age = jnp.where(gust, 0.0, s.wind_age + task.SIM_DT)
    wind = jnp.where(gust, gust_force, s.wind)
    decayed = wind * jnp.exp(-task.WIND_DECAY_PER_SECOND * task.SIM_DT)
    wind = jnp.where((age > task.WIND_ACTIVE_DURATION_SECONDS) | (jnp.abs(decayed) < 0.01), 0.0, decayed)

    force = a * task.FORCE_MAG * task.CONTROL_ACCELERATION_SCALE + task.WIND_CART_COUPLING * wind
    sin, cos = jnp.sin(s.theta), jnp.cos(s.theta)
    temp = (force + task.POLE_MASS_LENGTH * s.theta_dot**2 * sin - task.CART_LINEAR_DRAG * s.x_dot) / task.TOTAL_MASS
    theta_acc = (task.GRAVITY * sin - cos * temp - task.POLE_ANGULAR_DAMPING * s.theta_dot + s.coupling * wind) / (
        task.HALF_POLE_LENGTH * (4.0 / 3.0 - task.MASS_POLE * cos * cos / task.TOTAL_MASS)
    )
    x_acc = temp - task.POLE_MASS_LENGTH * theta_acc * cos / task.TOTAL_MASS

    x_dot = jnp.clip(s.x_dot + x_acc * task.SIM_DT, -task.MAX_SPEED, task.MAX_SPEED)
    x = s.x + x_dot * task.SIM_DT
    theta_dot = s.theta_dot + theta_acc * task.SIM_DT
    theta = s.theta + theta_dot * task.SIM_DT
    hit = jnp.abs(x) > s.track
    outward = hit & (x * x_dot > 0.0)
    x = jnp.clip(x, -s.track, s.track)
    x_dot = jnp.where(outward, -x_dot * task.CART_BOUNCE_RESTITUTION, x_dot)

    spin = jnp.abs(theta_dot)
    new = s._replace(
        x=x, x_dot=x_dot, theta=theta, theta_dot=theta_dot, wind=wind, wind_age=age,
        step=s.step + 1, wall_hits=s.wall_hits + hit,
        spun_out=(spin >= SPIN_CUTOFF) | (s.spun_out & (spin >= SPIN_RESUME)),
    )
    reward = (
        (jnp.cos(theta) + 1.0) / 2.0
        * jnp.maximum(0.0, 1.0 - jnp.abs(x / s.track))
        / (1.0 + (theta_dot / 5.0) ** 2)
        / (1.0 + a**2)
    )
    return new, reward, new.wall_hits >= task.MAX_WALL_HITS_PER_EPISODE


def observe(s):
    return jnp.stack([
        (s.x + s.track) / (2 * s.track), (s.track - s.x) / (2 * s.track), s.x_dot / task.MAX_SPEED,
        jnp.sin(s.theta), jnp.cos(s.theta), s.theta_dot / task.THETA_DOT_REF, s.wind / task.FORCE_MAG,
    ], axis=-1)


def privileged(s):
    """Extra critic inputs, unavailable to the deployed actor."""
    return jnp.stack([
        s.x, s.track / 3.0 - 1.0, 1.2 / s.track, s.coupling - 0.85, s.click / 15.0 - 1.0,
        s.wind_on, s.wall_hits, 2.0 * s.step / task.MAX_STEPS_PER_EPISODE - 1.0,
    ], axis=-1)
