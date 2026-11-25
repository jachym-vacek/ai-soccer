"""Lineup: which Agent plays each Team in each Match, and who gets each Action."""

import numpy as np
import pytest
import torch

from ai_soccer.lineup import AWAY, HOME, Lineup


class Const:
    """Plays one fixed movement everywhere and records each call's seats."""

    def __init__(self, movement: int):
        self.movement = movement
        self.calls: list[np.ndarray] = []
        self.obs: list[np.ndarray] = []

    def act(self, env, obs, seats):
        self.calls.append(seats.copy())
        self.obs.append(np.asarray(obs).copy())
        out = np.zeros((len(seats), 2), dtype=np.int64)
        out[:, 0] = self.movement
        return out


class NeverCalled:
    def act(self, env, obs, seats):
        raise AssertionError("the learner is never asked for Actions")


def batch(n=4, team_size=2):
    import soccer_core

    env = soccer_core.BatchEnv(n, config=f"[rules]\nteam_size = {team_size}\n", seed=0)
    return env, env.reset()


def test_each_seat_gets_its_agents_actions():
    env, obs = batch()
    a, b, c = Const(1), Const(2), Const(3)
    lineup = Lineup(4, team_size=2)
    lineup.seat(np.arange(4), HOME, a)
    lineup.seat(np.arange(4), AWAY, [b, c, b, a])
    actions, mask = lineup.act(env, obs)
    assert actions.shape == (4, 4, 2) and actions.dtype == np.int64
    assert (actions[:, :2, 0] == 1).all()
    assert actions[:, 2:, 0].tolist() == [[2, 2], [3, 3], [2, 2], [1, 1]]
    assert not mask.any()


def test_the_mask_marks_the_learners_seats_and_the_learner_is_never_called():
    env, obs = batch()
    learner, b = NeverCalled(), Const(2)
    lineup = Lineup(4, team_size=2, learner=learner)
    lineup.seat(np.arange(4), HOME, learner)
    lineup.seat(np.arange(4), AWAY, [learner, b, learner, b])
    actions, mask = lineup.act(env, obs)
    assert mask[:, :2].all()
    assert mask[:, 2:].tolist() == [[True, True], [False, False], [True, True], [False, False]]
    assert (actions[mask] == 0).all()
    assert (actions[~mask][:, 0] == 2).all()


def test_each_agent_is_called_once_per_step_with_all_its_seats_in_first_seated_order():
    env, obs = batch()
    a, b = Const(1), Const(2)
    order = []
    for agent, name in ((a, "a"), (b, "b")):
        original = agent.act
        agent.act = lambda env, o, s, original=original, name=name: (order.append(name), original(env, o, s))[1]
    lineup = Lineup(4, team_size=2)
    lineup.seat(np.arange(4), HOME, a)
    lineup.seat(np.array([0, 1]), AWAY, b)
    lineup.seat(np.array([2, 3]), AWAY, a)
    lineup.act(env, obs)
    assert order == ["a", "b"]
    assert len(a.calls) == 1 and len(b.calls) == 1
    home = [(m, p) for m in range(4) for p in (0, 1)]
    assert sorted(map(tuple, a.calls[0].tolist())) == sorted(home + [(2, 2), (2, 3), (3, 2), (3, 3)])
    assert b.calls[0].tolist() == [[0, 2], [0, 3], [1, 2], [1, 3]]


def test_an_agent_sees_the_observations_of_its_own_seats():
    env, obs = batch()
    a, b = Const(1), Const(2)
    lineup = Lineup(4, team_size=2)
    lineup.seat(np.arange(4), HOME, a)
    lineup.seat(np.arange(4), AWAY, b)
    lineup.act(env, obs)
    for agent in (a, b):
        seats = agent.calls[0]
        assert np.array_equal(agent.obs[0], obs[seats[:, 0], seats[:, 1]])


def test_torch_observations_reach_agents_as_tensors_on_their_device():
    env, obs = batch()
    seen = []

    class Torchy(Const):
        def act(self, env, o, seats):
            seen.append(o)
            return super().act(env, o, seats)

    lineup = Lineup(4, team_size=2)
    lineup.seat(np.arange(4), HOME, Torchy(1))
    lineup.seat(np.arange(4), AWAY, Torchy(2))
    lineup.act(env, torch.from_numpy(obs))
    assert all(isinstance(o, torch.Tensor) and o.shape[-1] == obs.shape[-1] for o in seen)


def test_reseating_changes_who_plays_from_the_next_step():
    env, obs = batch()
    a, b, c = Const(1), Const(2), Const(3)
    lineup = Lineup(4, team_size=2)
    lineup.seat(np.arange(4), HOME, a)
    lineup.seat(np.arange(4), AWAY, b)
    lineup.seat(np.array([1]), AWAY, c)
    actions, _ = lineup.act(env, obs)
    assert actions[:, 2, 0].tolist() == [2, 3, 2, 2]


def test_an_agent_no_longer_seated_is_not_called():
    env, obs = batch()
    a, b = Const(1), Const(2)
    lineup = Lineup(4, team_size=2)
    lineup.seat(np.arange(4), HOME, a)
    lineup.seat(np.arange(4), AWAY, b)
    lineup.seat(np.arange(4), AWAY, a)
    lineup.act(env, obs)
    assert b.calls == []


def test_every_seat_must_be_filled_before_acting():
    env, obs = batch()
    lineup = Lineup(4, team_size=2)
    lineup.seat(np.arange(4), HOME, Const(1))
    with pytest.raises(ValueError, match="empty"):
        lineup.act(env, obs)
