"""Rebuilding a Policy from saved state."""

import torch

from ai_soccer.config import NetworkConfig
from ai_soccer.policy import ActorCritic, load_policy

NET = NetworkConfig(hidden=[16], activation="tanh")


def test_load_policy_rebuilds_a_saved_net_ready_for_play():
    torch.manual_seed(0)
    saved = ActorCritic(10, NET)
    obs = torch.randn(4, 10)

    net = load_policy(10, NET, saved.state_dict(), "cpu")

    assert not net.training
    assert torch.equal(net.actor(obs), saved.actor(obs))
    assert torch.equal(net.value(obs), saved.value(obs))


def test_load_policy_can_take_only_the_actors_state():
    torch.manual_seed(0)
    saved = ActorCritic(10, NET)
    obs = torch.randn(4, 10)

    net = load_policy(10, NET, saved.actor.state_dict(), "cpu", actor_only=True)

    assert not net.training
    assert torch.equal(net.actor(obs), saved.actor(obs))
