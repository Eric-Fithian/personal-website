"""Lower-bound the best possible windless return by gradient ascent on open-loop action sequences."""

import jax
import jax.numpy as jnp
import optax

import cartpole_jax_env as env
import train_cartpole_ppo as task

RESTARTS = 64


def main():
    for track in (1.2, 2.4, 4.8):
        state = env.reset_task(jax.random.key(0), RESTARTS)
        state = state._replace(x=0 * state.x, x_dot=0 * state.x, theta_dot=0 * state.x + 0.01, track=0 * state.x + track)
        print(f"track {track}: best windless return from hanging {optimize(state):.0f} / 1800", flush=True)


@jax.jit
def optimize(state):
    n = RESTARTS
    calm = jnp.zeros(n, bool), jnp.zeros(n)
    swing_steps = 480

    def total(params):
        # The tail is a linear balancing feedback because open-loop balancing is unstable.
        raw, gains = params

        def advance(carry, xs):
            s = carry
            u, t = xs
            angle = jnp.arctan2(jnp.sin(s.theta), jnp.cos(s.theta))
            features = jnp.stack([angle, s.theta_dot, s.x, s.x_dot])
            blend = jnp.where(t < swing_steps, 0.0, 1.0)
            action = jnp.tanh((1 - blend) * u + blend * (gains * features).sum(0))
            new, reward, _ = env.step(s, action, *calm)
            return new, reward

        controls = jnp.concatenate([raw, jnp.zeros((task.MAX_STEPS_PER_EPISODE - swing_steps, n))])
        _, rewards = jax.lax.scan(advance, state, (controls, jnp.arange(task.MAX_STEPS_PER_EPISODE)))
        return rewards.sum(0)

    knots = jax.random.normal(jax.random.key(1), (17, n)) * 1.5
    raw = jax.image.resize(knots, (swing_steps, n), "cubic")
    gains = jnp.tile(jnp.array([[8.0], [2.0], [0.4], [0.8]]), (1, n))
    optimizer = optax.chain(optax.clip(1.0), optax.adam(0.03))

    def climb(carry, _):
        params, opt, best = carry
        value, pull = jax.vjp(total, params)
        # Per-restart normalisation: chaotic trajectories otherwise dominate the update.
        grads = pull(jnp.ones(n))[0]
        norm = jnp.sqrt(sum((g**2).sum(0) for g in grads)) + 1e-9
        updates, opt = optimizer.update(jax.tree.map(lambda g: -jnp.nan_to_num(g / norm), grads), opt)
        return (optax.apply_updates(params, updates), opt, jnp.maximum(best, value)), None

    (_, _, best), _ = jax.lax.scan(climb, ((raw, gains), optimizer.init((raw, gains)), jnp.zeros(n)), None, length=800)
    return best.max()


if __name__ == "__main__":
    main()
