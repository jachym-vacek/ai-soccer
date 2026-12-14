# Training

```sh
cd python
uv run python -m ai_soccer.train ../configs/1v1.toml --name my-1v1
uv run python -m ai_soccer.train ../configs/2v2.toml --name my-2v2 \
    --init-from ../runs/my-1v1/checkpoints/ckpt_001520.pt
```

`configs/2v2.toml` and `configs/3v3.toml` use their Team size's preset (Pitch size,
Kickoff formation: `rules.kickoff_distance` and `rules.kickoff_spread_degrees`), each
overridable. One shared Policy plays every Player of a Team; the Goal Reward is shared
by the Team, Shaping Rewards are individual. Observation size does not depend on Team
size, so `--init-from` can warm-start a run from a Checkpoint of a smaller Team size
(network and sensors must match; the source is recorded in `init_from.txt`).

## Reference 2v2 run

2026-11-25, `runs/2v2-warm`: `configs/2v2.toml` warm-started from the
1v1 `ckpt_001520`, 150M Decision Steps in 67 min on CUDA. Before any 2v2 training the 1v1
Policy draws even with a 2v2 Scripted Bot Team (W30 D73 L25 over 128 Matches); it dips
for ~80 iterations while adapting, then pulls ahead. Its final `ckpt_001140` over 256
fresh evaluation Matches: Scripted Bot Team W199 D47 L10 (goals 414-47), Random W255 D1
L0 (2042-5).

## Config and the Python env

Config is TOML with `physics`, `rules`, `sensors` and `rewards` sections; any field you
leave out comes from the preset for `rules.team_size` (`Config::preset` in
`crates/soccer-core/src/config.rs`). Unknown keys are errors.

```python
import soccer_core
env = soccer_core.BatchEnv(1024, config="[rules]\nteam_size = 1\n", seed=0)
obs = env.reset()                                  # float32 [matches, players, obs_len]
obs, rew, done = env.step(env.random_actions())    # actions: int64 [matches, players, 2]
```

Actions and Observations are in each Player's mirrored frame (its Team attacks +x).
Output arrays are reused in place on every call (zero-copy); copy them to keep them.
