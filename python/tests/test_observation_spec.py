"""The Observation signature, as Python sees it: text from soccer_core, stored and passed back."""

from pathlib import Path

import pytest
import soccer_core
import torch

from ai_soccer.config import NetworkConfig, load_experiment
from ai_soccer.policy import ActorCritic
from ai_soccer.weights import export_policy, read_policy

FIXTURES = Path(__file__).resolve().parents[2] / "crates" / "soccer-core" / "tests" / "fixtures"


def test_soccer_core_gives_the_spec_of_a_config_and_explains_mismatches():
    line = soccer_core.observation_spec("")
    sector = soccer_core.observation_spec('[sensors]\nray_shape = "sector"\n')
    assert soccer_core.observation_spec_mismatch(line, line) is None
    why = soccer_core.observation_spec_mismatch(line, sector)
    assert "ray_shape" in why
    assert soccer_core.observation_spec_mismatch(line, soccer_core.observation_spec("[rules]\nteam_size = 2\n")) is None
    with pytest.raises(ValueError):
        soccer_core.observation_spec_mismatch("nonsense [", line)


def test_an_experiment_knows_its_observation_spec():
    exp = load_experiment('[sensors]\nray_shape = "sector"\n')
    assert exp.observation_spec == soccer_core.observation_spec('[sensors]\nray_shape = "sector"\n')


def test_exported_policies_carry_the_spec_and_old_files_read_without_one(tmp_path):
    torch.manual_seed(0)
    net = ActorCritic(12, NetworkConfig(hidden=[8]))
    spec = soccer_core.observation_spec("")
    export_policy(net, tmp_path / "p.policy.bin", spec)
    assert read_policy(tmp_path / "p.policy.bin").spec == spec
    old = read_policy(FIXTURES / "parity_v1.policy.bin")
    new = read_policy(FIXTURES / "parity.policy.bin")
    assert old.spec is None and new.spec == spec
    x = torch.rand(3, 12).numpy()
    assert (old.logits(x) == new.logits(x)).all()
