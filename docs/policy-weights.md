# Policy weight file (`*.policy.bin`)

Every Checkpoint in `runs/<name>/checkpoints/` is written twice:

- `ckpt_NNNNNN.pt`: PyTorch state (actor + critic, optimizer, iteration) for Python; see [run-folder.md](run-folder.md).
- `ckpt_NNNNNN.policy.bin`: the Policy (actor only) for the Rust-side MLP inference
  (ADR-0002). This document is its format.

Both are written to a `.tmp` file and renamed into place, so a reader polling the
folder never sees a partial file. Writer: `python/ai_soccer/weights.py::export_policy`.
Reference reader and forward pass (what Rust must match): `read_policy` / `PolicyFile.logits`
in the same file.

## Layout (version 1)

All integers are unsigned little-endian; all floats are IEEE-754 `f32` little-endian.

| Field         | Type                    | Value / meaning                                     |
|---------------|-------------------------|-----------------------------------------------------|
| magic         | 4 bytes                 | ASCII `AISP`                                         |
| version       | u32                     | `1`                                                 |
| obs_len       | u32                     | input size: one stacked Observation                 |
| n_heads       | u32                     | number of Action heads, `2`                          |
| head_sizes    | u32 × n_heads           | `9, 2` (movement, Kick)                             |
| n_layers      | u32                     | number of dense layers (hidden layers + output)     |
| layers        | n_layers × *layer*      | in forward order                                    |

Each *layer*:

| Field      | Type                  | Meaning                                                    |
|------------|-----------------------|------------------------------------------------------------|
| in         | u32                   | input size (layer 0: `obs_len`; else previous `out`)       |
| out        | u32                   | output size (last layer: sum of `head_sizes` = 11)         |
| act_len    | u8                    | length of the activation name                              |
| activation | act_len bytes, ASCII  | applied after this layer, see below                        |
| weight     | f32 × (out · in)      | row-major `[out][in]` (PyTorch `nn.Linear.weight`)         |
| bias       | f32 × out             |                                                            |

The file ends right after the last layer; trailing bytes are an error.

Activations: `relu` (max(x, 0)), `tanh`, `sigmoid` (1 / (1 + e^-x)),
`elu` (x if x > 0 else e^x − 1), `identity`. The last layer is always `identity`.

## Forward pass

```
x = observation                       # f32[obs_len], as produced by soccer-core
for layer in layers:
    y[o] = bias[o] + sum_i weight[o][i] * x[i]
    x = activation(y)
logits = x                            # f32[11]
movement_logits = logits[0..9]        # index = soccer-core Movement index
kick_logits     = logits[9..11]       # index 0 = no Kick, 1 = Kick
```

The Action is chosen per head: sample from `softmax(head_logits)` (how the Policy is
trained and evaluated) or take the argmax (deterministic play). The Action is in the
Player's mirrored frame, exactly like `soccer_core.BatchEnv.step` expects.

The Observation layout (Rays, Body Sense, frame stack) and its size are defined by
soccer-core and the run's `config.toml` (`sensors` section). A reader must check that
`obs_len` equals the Observation length of the config it plays with.

The format carries no normalisation: the Policy consumes raw soccer-core Observations.
Any future change to the layout bumps `version`.
