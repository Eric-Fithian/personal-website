"""Assert the JAX port matches the original environment under identical actions and gusts."""

import jax
import jax.numpy as jnp
import numpy

import cartpole_jax_env as port
import train_cartpole_ppo as task


def main():
    jax.config.update("jax_enable_x64", True)
    step = jax.jit(port.step)
    worst, hits = 0.0, 0
    for seed in range(8):
        env = task.WebsiteCartPoleEnv(seed=seed)
        env.reset(seed=seed)
        n = 1
        state = port.reset_task(jax.random.key(0), n)._replace(
            **{k: jnp.array([v]) for k, v in dict(
                x=env._x, x_dot=env._x_dot, theta=env._theta, theta_dot=env._theta_dot, track=env._track_half_length,
                coupling=env._wind_pole_coupling, click=env._click_wind_force).items()})
        action_rng = numpy.random.default_rng(seed)
        done = False
        action = 0.0
        while not done:
            action = numpy.clip(0.99 * action + action_rng.normal(0, 0.12), -1.2, 1.2)
            age, wind = env._wind_age_seconds, env._wind_force
            observation, reward, terminated, truncated, _ = env.step([action])
            gust = env._wind_age_seconds == 0.0
            undecayed = env._wind_force / numpy.exp(-task.WIND_DECAY_PER_SECOND * task.SIM_DT)
            state, r, done_port = step(state, jnp.array([action]), jnp.array([gust]), jnp.array([undecayed]))
            worst = max(worst, abs(float(r[0]) - reward), numpy.abs(numpy.asarray(port.observe(state))[0] - observation).max())
            assert bool(done_port[0]) == terminated
            done = terminated or truncated
        hits += env._wall_hit_count
    print(f"max error {worst:.2e}, wall hits exercised {hits}")
    assert worst < 1e-6 and hits > 0


if __name__ == "__main__":
    main()
