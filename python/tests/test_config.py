"""Experiment config: sim sections go to soccer_core, the rest configure training."""

import tomllib

import pytest

from ai_soccer.config import load_experiment


def test_empty_config_uses_defaults_and_the_1v1_preset():
    exp = load_experiment("")
    assert exp.network.hidden == [256, 256]
    assert exp.network.activation == "tanh"
    assert 0.0 < exp.selfplay.latest_ratio <= 1.0
    resolved = tomllib.loads(exp.resolved_toml())
    assert resolved["rules"]["team_size"] == 1
    assert resolved["sensors"]["rays"] == 32
    assert resolved["network"]["hidden"] == [256, 256]
    assert set(resolved) >= {"physics", "rules", "sensors", "rewards", "network", "training", "selfplay"}


def test_sections_override_defaults_and_resolved_config_round_trips():
    exp = load_experiment(
        "[network]\nhidden = [64]\nactivation = 'relu'\n"
        "[training]\nseed = 7\n"
        "[sensors]\nrays = 16\n"
    )
    assert exp.network.hidden == [64]
    assert exp.training.seed == 7
    again = load_experiment(exp.resolved_toml())
    assert again == exp
    assert tomllib.loads(again.resolved_toml())["sensors"]["rays"] == 16


@pytest.mark.parametrize(
    "text",
    [
        "[training]\nnot_a_field = 1\n",
        "[nonsense]\nx = 1\n",
        "[physics]\nnot_a_field = 1\n",
        "[network]\nactivation = 'swishy'\n",
    ],
)
def test_unknown_keys_and_bad_values_are_errors(text):
    with pytest.raises(ValueError):
        load_experiment(text)
