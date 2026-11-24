"""Smoke tests for the `soccer_core` Python bindings."""

import numpy as np
import pytest

import soccer_core


def test_batch_of_matches_steps_with_contiguous_numpy_outputs():
    env = soccer_core.BatchEnv(8, seed=1)
    assert env.players_per_match == 2
    assert env.observation_len == 3 * (32 * 6 + 4)

    obs = env.reset()
    assert obs.shape == (8, 2, env.observation_len)
    assert obs.dtype == np.float32 and obs.flags.c_contiguous

    for _ in range(20):
        obs, rew, done = env.step(env.random_actions())
    assert obs.shape == (8, 2, env.observation_len)
    assert rew.shape == (8, 2) and rew.dtype == np.float32
    assert done.shape == (8,) and done.dtype == np.bool_
    assert np.isfinite(obs).all() and np.isfinite(rew).all()


def test_step_writes_into_the_same_arrays_zero_copy():
    env = soccer_core.BatchEnv(2)
    obs = env.reset()
    obs2, rew, done = env.step(np.zeros((2, 2, 2), dtype=np.int64))
    assert np.shares_memory(obs, obs2)
    rew2 = env.step(np.zeros((2, 2, 2), dtype=np.int64))[1]
    assert np.shares_memory(rew, rew2)


def test_same_seed_gives_identical_trajectories():
    def run(seed):
        env = soccer_core.BatchEnv(4, seed=seed)
        env.reset()
        return [env.step(env.random_actions())[0].copy() for _ in range(30)]

    assert all(np.array_equal(a, b) for a, b in zip(run(3), run(3)))
    assert not all(np.array_equal(a, b) for a, b in zip(run(3), run(4)))


def test_config_toml_overrides_the_preset():
    env = soccer_core.BatchEnv(
        1, config="[rules]\nteam_size = 2\n[sensors]\nrays = 16\nframe_stack = 2\n"
    )
    assert env.players_per_match == 4
    assert env.observation_len == 2 * (16 * 6 + 4)
    assert "team_size = 2" in env.config_toml


def test_invalid_input_raises_value_error():
    with pytest.raises(ValueError):
        soccer_core.BatchEnv(1, config="[physics]\nnot_a_field = 1\n")
    env = soccer_core.BatchEnv(1)
    with pytest.raises(ValueError):
        env.step(np.full((1, 2, 2), 9, dtype=np.int64))


def test_scripted_bot_beats_random_agent():
    env = soccer_core.BatchEnv(16, config="[rules]\nmatch_seconds = 30.0\n", seed=0)
    env.reset()
    goals = np.zeros(2)
    for _ in range(15 * 30):
        bot = env.scripted_bot_actions()
        rnd = env.random_actions()
        actions = np.concatenate([bot[:, :1], rnd[:, 1:]], axis=1)  # Home = bot
        scores_before = env.scores()
        _, _, done = env.step(np.ascontiguousarray(actions))
        # Count Goals up to the end of each Match (scores reset after done).
        goals += np.where(done[:, None], 0, env.scores() - scores_before).sum(axis=0)
    assert goals[0] > goals[1]


def test_previous_scores_hold_each_ended_matchs_final_score():
    env = soccer_core.BatchEnv(16, config="[rules]\nmatch_seconds = 30.0\n", seed=0)
    env.reset()
    assert env.previous_scores().shape == (16, 2)
    assert (env.previous_scores() == 0).all()
    for _ in range(15 * 30):
        bot = env.scripted_bot_actions()
        rnd = env.random_actions()
        actions = np.concatenate([bot[:, :1], rnd[:, 1:]], axis=1)
        last = env.scores()
        _, _, done = env.step(np.ascontiguousarray(actions))
    assert done.all() and (env.scores() == 0).all()
    final = env.previous_scores()
    assert (final >= last).all() and final.sum() > 0
