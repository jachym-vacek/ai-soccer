# Run folder (`runs/<name>/`)

A Run is one training of a Policy from an experiment config, and the folder it
writes. Python creates it and writes everything in it
(`python/ai_soccer/runs.py::Run`). The Viewer only reads it
(`crates/viewer/src/runs.rs::Run`).

| Path                               | Written                 | Read by                                     |
|------------------------------------|-------------------------|---------------------------------------------|
| `config.toml`                      | once, at the start      | Python (`Run.open`), Viewer                 |
| `checkpoints/ckpt_NNNNNN.pt`       | every Checkpoint        | Python (evaluation, warm-start)             |
| `checkpoints/ckpt_NNNNNN.policy.bin` | every Checkpoint      | Viewer, headless example                    |
| `ratings.json`                     | after each Checkpoint   | Viewer (leaderboard)                        |
| `init_from.txt`                    | at the start, if warm-started | people                              |
| `tb/`                              | every `log_interval`    | TensorBoard                                 |

`NNNNNN` is the PPO iteration, zero-padded, so name order is age order. The
Checkpoint and Ratings files are written to a temporary file and renamed into
place (`files.write_atomic`), so a reader polling the folder never sees a
partial file.

## `config.toml`

The fully resolved experiment config the Run was started from. It has the
simulation sections `soccer_core.SIM_SECTIONS` (`physics`, `rules`, `sensors`,
`rewards`, every field filled in from the Team-size preset) and Python's own
sections (`network`, `training`, `selfplay`). Rust reads only the simulation
sections and ignores the rest. Python rejects unknown sections before a Run
starts, so the frozen file never holds one.

## `checkpoints/ckpt_NNNNNN.pt`

A `torch.save` dict, loaded as `runs.CheckpointState`:

| Key              | Meaning                                                  |
|------------------|----------------------------------------------------------|
| `iteration`      | PPO iteration of the Checkpoint                          |
| `decision_steps` | Decision Steps so far, summed over all training Players  |
| `obs_len`        | length of one stacked Observation                        |
| `network`        | the `[network]` config, as a dict                        |
| `model`          | the whole ActorCritic's state dict (actor and critic)    |
| `optimizer`      | the Adam optimizer's state dict                          |
| `observation`    | the Observation spec text the Policy was trained with ([policy-weights.md](policy-weights.md#observation-spec)); absent in older Checkpoints |

## `checkpoints/ckpt_NNNNNN.policy.bin`

The same Checkpoint's Policy (actor only), for Rust inference. See
[policy-weights.md](policy-weights.md).

## `ratings.json`

The Elo leaderboard (`selfplay.Ratings.save`), rewritten after every
Checkpoint:

```json
{
  "anchor": "random",
  "k": 16.0,
  "initial": 1000.0,
  "leaderboard": [
    {
      "name": "ckpt_001060", "elo": 1890.86, "matches": 896,
      "iteration": 1060, "decision_steps": 138936320, "wall_seconds": 3709.4,
      "win_rate_vs_random": 1.0, "win_rate_vs_scripted_bot": 0.8046875
    }
  ]
}
```

The leaderboard is sorted best first. Every entry has `name`, `elo` and
`matches`. Checkpoint entries also carry the `runs.RatingMeta` fields
(`iteration` onwards), measured in the evaluation Matches that rated them;
`random` and `scripted_bot` don't. The anchor's Rating never changes. The
Viewer treats the `RatingMeta` fields as optional.

## `init_from.txt`

One line: the path of the Checkpoint `.pt` this Run was warm-started from
(`--init-from`). Absent for a Run trained from scratch.
