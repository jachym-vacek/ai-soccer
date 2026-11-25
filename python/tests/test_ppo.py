"""PPO pieces: GAE and the clipped update."""

import dataclasses

import pytest
import torch

from ai_soccer.config import NetworkConfig, TrainingConfig
from ai_soccer.policy import ActorCritic
from ai_soccer.ppo import gae, ppo_update
from ai_soccer.rollout import Rollout


def test_gae_cuts_the_return_where_a_match_ended():
    # One Player, 3 Decision Steps. done[s] = a new Match started before step
    # s, so the trajectory is cut between steps 0 and 1. With lambda = 1 the
    # advantage is the discounted return minus the value.
    rew = torch.tensor([1.0, 0.0, 2.0]).view(3, 1, 1)
    val = torch.full((3, 1, 1), 0.5)
    done = torch.tensor([0.0, 1.0, 0.0]).view(3, 1)
    adv, ret = gae(rew, val, done, next_value=torch.ones(1, 1), next_done=torch.zeros(1), gamma=0.9, lam=1.0)
    # step 2: 2 + 0.9 * 1 (bootstrap);  step 1: 0 + 0.9 * 2.9;  step 0: just 1
    assert ret.view(-1).tolist() == pytest.approx([1.0, 2.61, 2.9])
    assert adv.view(-1).tolist() == pytest.approx([0.5, 2.11, 2.4])


def test_gae_does_not_bootstrap_past_a_match_that_ended_on_the_last_step():
    rew = torch.ones(2, 1, 1)
    val = torch.zeros(2, 1, 1)
    done = torch.zeros(2, 1)
    _, ret = gae(rew, val, done, next_value=torch.full((1, 1), 100.0), next_done=torch.ones(1), gamma=0.5, lam=1.0)
    assert ret.view(-1).tolist() == pytest.approx([1.5, 1.0])


def tiny_rollout(T=4, N=3, P=2, O=6):
    g = torch.Generator().manual_seed(0)
    mask = torch.ones(T, N, P, dtype=torch.bool)
    mask[:, 0, 1] = False  # one Player is not the learner
    return Rollout(
        obs=torch.randn(T, N, P, O, generator=g),
        act=torch.randint(0, 2, (T, N, P, 2), generator=g),
        logp=torch.full((T, N, P), -2.0),
        rew=torch.randn(T, N, P, generator=g),
        val=torch.zeros(T, N, P),
        done=torch.zeros(T, N),
        mask=mask,
        next_obs=torch.randn(N, P, O, generator=g),
        next_done=torch.zeros(N),
    )


def count_steps(opt):
    calls = []
    original = opt.step
    opt.step = lambda *a, **k: (calls.append(1), original(*a, **k))[1]
    return calls


def test_update_trains_only_on_the_learners_samples_and_reports_losses():
    torch.manual_seed(0)
    net = ActorCritic(6, NetworkConfig(hidden=[8]))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    steps = count_steps(opt)
    cfg = TrainingConfig(update_epochs=3, minibatches=2)
    before = [p.detach().clone() for p in net.parameters()]
    stats = ppo_update(net, opt, tiny_rollout(), cfg)
    assert stats.learner_samples == 4 * 3 * 2 - 4
    assert len(steps) == 3 * 2
    assert all(torch.isfinite(torch.tensor(v)) for v in dataclasses.asdict(stats).values() if v == v)
    assert any(not torch.equal(a, b) for a, b in zip(before, net.parameters()))


def test_target_kl_stops_the_update_after_the_first_epoch():
    torch.manual_seed(0)
    net = ActorCritic(6, NetworkConfig(hidden=[8]))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    steps = count_steps(opt)
    ppo_update(net, opt, tiny_rollout(), TrainingConfig(update_epochs=4, minibatches=2, target_kl=1e-12))
    assert len(steps) == 2
