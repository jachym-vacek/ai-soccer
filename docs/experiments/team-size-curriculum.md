# Team-size curriculum: 3v3 → 4v4 → 5v5 vs 5v5 from scratch

Issue #31. Run 2026-11-25/26 with `python/scripts/team_size_curriculum.py` into
`runs/team-size-curriculum/` (`results.json`, `done.json`, one log per Run).

**Question:** does stepping up Team sizes give a better 5v5 Policy than training
5v5 from scratch on the same compute?

**Verdict:** yes, by a wide margin. The 5v5 Policy from scratch never learned to
play. The curriculum's 5v5 Policy beats it 501–11–0, but it still loses to the
5v5 Scripted Bot Team, so stepping up does not yet give a *good* 5v5 Policy.

## Setup

| Arm | Runs | Decision Steps | Wall time |
|---|---|---|---|
| Curriculum | `2v2-warm` ckpt_001140 → `3v3` → `4v4` → `5v5`, each `--init-from` the previous Run's final Checkpoint | 3 × 100M | 2.2 h |
| Scratch | `scratch` (`configs/5v5-scratch.toml`) | 300M | 2.6 h |

- Both arms use the same recipe as `2v2-warm`. LR and Shaping Rewards restart at full weight in every Run and fade over its first half. The Opponent Pool is fresh. Scripted Bot share is 5%.
- The compute behind the 1v1 and 2v2 Runs is not counted (sunk cost).
- Pitch per Team size: 3v3 40×26, 4v4 46×30, 5v5 52×34. Ray range stays 30.
- One seed per arm.
- "Final" means the latest Checkpoint: ckpt_000760 for the curriculum steps, ckpt_002280 for scratch. Checkpoints are written every 20 iterations, so the last few iterations of each Run have none.

## Results

Final 5v5 Checkpoints:

| | Head-to-head (512) | vs Random (256) | vs Scripted Bot Team (256) |
|---|---|---|---|
| Curriculum `5v5` | **W501 D11 L0**, Goals 1799–10 | W255 D1 L0, Goals 1244–0 | W44 D57 L155, Goals 221–414 |
| Scratch | — | W13 D243 L0, Goals 13–0 | W0 D3 L253, Goals 7–945 |

The head-to-head is nowhere near the ±10% band agreed for adding seeds or a
full-budget (~550–600M) control, so neither was run.

Record against the Scripted Bot Team during training (128 Matches per Checkpoint, from the logs):

| Run | it 20 | it 200 | it 400 | it 600 | final |
|---|---|---|---|---|---|
| `3v3` | W38 D46 L44 | W42 D39 L47 | W68 D38 L22 | W80 D24 L24 | W70 D38 L20 |
| `4v4` | W26 D40 L62 | W20 D23 L85 | W21 D24 L83 | W33 D37 L58 | W54 D35 L39 |
| `5v5` | W38 D34 L56 | W40 D21 L67 | W40 D32 L56 | W35 D33 L60 | W22 D30 L76 |
| `scratch` | W0 D1 L127 | W0 D2 L126 | W0 D1 L127 | W0 D4 L124 | W0 D0 L128 |

## Observations

- **Scratch got stuck early.** Its Elo rose to about 1015 by iteration 400 and stayed there for the remaining 1900 iterations. Against Random it mostly draws 0–0. In the Viewer, all ten Players run to the centre spot at Kickoff and ignore the Ball once it leaves. Likely causes (not tested):
  - Goals scored by chance are rare with 10 Players on the big Pitch.
  - The Goal Reward is shared by five teammates, so the Policy can hardly tell which Player's action earned it.
  - The Shaping Rewards faded out (by iteration ~1150) before the Policy learned to follow the Ball.
  - The Ball is often out of Ray range or hidden in the crowd.
- **The curriculum Policy kept its skills at every step.** Each step starts out beating Random and roughly matching that size's Bot Team.
- **Each step up made the Bot Team harder to beat.** 3v3 beat its Bot Team clearly. 4v4 dropped well below its Bot Team mid-Run and only reached parity at the end. 5v5 never beat its Bot Team and finished worse than it started, while its in-Run Elo kept rising. That pattern suggests Self-play drifting away from what beats the Bot, with only 5% Bot Matches to anchor it.
- **The Scripted Bot Team is stronger at 5v5 than expected.** It was meant as a sanity floor because the bots just swarm the Ball, but the curriculum Policy does not clear it.

## Caveats

- One seed per arm. The margin is far too large for seed noise to explain, but the curriculum's record against the Bot Team at each step may vary between seeds.
- Elo is only comparable within one Run.
- Ray range 30 is short for the 52×34 Pitch (diagonal ~62). That handicaps both arms equally, but it may cap how well any 5v5 Policy can play.
- Not yet checked by hand in the Viewer: how the curriculum `5v5` Policy plays.

## Open follow-ups

- Why does the curriculum lose ground to the Bot Team at 4v4 and 5v5? Things to try: a larger Scripted Bot share, longer steps, a longer Ray range, or Shaping Rewards that don't restart at full weight on a warm start.
- Whether the scratch arm can learn at all with a different recipe (slower Shaping anneal, a larger Bot share). That would no longer be the equal-recipe comparison this experiment made.
