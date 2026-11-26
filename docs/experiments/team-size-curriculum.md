# Team-size curriculum: 3v3 → 4v4 → 5v5 vs 5v5 from scratch

Issue #31. Run 2026-11-25/26 with `python/scripts/team_size_curriculum.py` into
`runs/team-size-curriculum/` (`results.json`, `done.json`, one log per Run).

**Question:** does stepping up Team sizes give a better 5v5 Policy than training
5v5 from scratch on the same compute?

**Verdict:** yes, by a wide margin. The 5v5 Policy from scratch never learned to
play. The curriculum's 5v5 Policy beats it 501–11–0, but it still loses to the
5v5 Scripted Bot Team, so stepping up does not yet give a *good* 5v5 Policy.
The diagnosis below finds that each warm-started step first makes the Policy
worse. The best 5v5 Policy so far is the 4v4 final playing 5v5 untrained, which
beats the Bot Team W116 D95 L45.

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

## Diagnosis: why the curriculum 5v5 loses to the Bot Team

These are evaluation-only probes of the Checkpoints above, plus four short 60-iteration test Runs. All records are over 256 Matches against the Team size's Scripted Bot Team unless noted. The probe scripts were throwaway and are not in the repo.

**1. Each step's training makes the Policy worse at first.** A step's source Checkpoint, untrained, beats the new size's Bot Team better than the step's own final does:

| Step | Source Checkpoint, untrained | Step's ckpt_000020 | Step's final |
|---|---|---|---|
| 3v3 | `2v2-warm` final: W112 D131 L13 | W89 D96 L71 | W141 D58 L57 |
| 4v4 | `3v3` final: W118 D110 L28 | W49 D68 L139 | W104 D77 L75 |
| 5v5 | `4v4` final: W116 D95 L45 | W81 D61 L114 | W51 D69 L136 |

At 5v5 the drop never recovers. The `4v4` final also beats the `5v5` final head-to-head at 5v5, W160 D47 L49 (from the 4v4 side). So the best 5v5 Policy we have is the 4v4 final, playing 5v5 with no further training.

**2. Each step still adds skill that carries over.** Each size's final played at 5v5, untrained, against the 5v5 Bot Team:

| Final | Result | Goals |
|---|---|---|
| 1v1 | W0 D94 L162 | 0–244 |
| 2v2 | W14 D234 L8 | 16–9 |
| 3v3 | W51 D190 L15 | 65–21 |
| 4v4 | W116 D95 L45 | 239–126 |

The small-Team Policies play a cautious game with few Goals. The 5v5 final plays an open one (235–389) that the Bot Team punishes.

**3. Not the Pitch, Ray range or Occlusion.** The 5v5 final against the Bot Team, 5 a side:
- on the 40×26 Pitch: W42 D61 L153
- on 46×30: W43 D40 L173
- on 52×34: W51 D69 L136
- with Occlusion off: W36 D50 L170

Pitch size is not part of the Observation, so the Pitch probes are clean. In a crowd, both Teams lose sight of the Ball about equally: a Player sees no Ball on any Ray in 45% of Decision Steps, against 49% for the Bot Team.

**4. The warm-start causes a shock.** The learning rate anneals to about 0 by the end of each Run. The next step restarts at 3e-4 with a fresh Adam optimiser, so its first PPO update is violent:

| | approx KL | clip fraction |
|---|---|---|
| End of `4v4` | ~1e-5 | 0 |
| First update of `5v5` | 0.023 | 0.47 |
| First update at learning rate 3e-5 | 0.0025 | 0.012 |

The critic is not the problem: explained variance is about 0.73 from the start.

**5. A gentler start delays the slide but doesn't stop it.** Four 60-iteration test 5v5 Runs from the `4v4` final, one change each, against the Bot Team:

| Variant | it 20 | it 40 | it 60 |
|---|---|---|---|
| as run | W44 D64 L148 | W45 D60 L151 | W39 D44 L173 |
| no Shaping Rewards | W45 D50 L161 | W10 D33 L213 | W18 D34 L204 |
| learning rate 3e-5 | W100 D78 L78 | W98 D67 L91 | W66 D54 L136 |
| 25% Bot Matches | W82 D68 L106 | W31 D55 L170 | W59 D77 L120 |

Shaping Rewards restarting at full weight are not the cause. The lower learning rate removes the shock, but the Policy still drifts away from what beats the Bot Team. Meanwhile its in-Run Elo keeps rising, and in the full Run the final is only even with ckpt_000020 head-to-head (W104 D53 L99). That looks like Self-play drifting in circles: each warm-started Run's Opponent Pool starts empty, so the source Policy, which beats the Bot Team, is never an opponent the learner must keep beating. This part is a hypothesis; nothing has tested it yet.

## Open follow-ups

- Fix the warm-start, then rerun 4v4 → 5v5. Two changes would test the hypothesis:
  - a gentle restart: a low or warmed-up learning rate, or carrying over the optimiser state;
  - seeding the Opponent Pool with the source Checkpoint (and earlier steps' finals), so the learner has to keep beating them. A larger Bot share is the cheaper alternative.
- Whether the scratch arm can learn at all with a different recipe (slower Shaping anneal, a larger Bot share). That would no longer be the equal-recipe comparison this experiment made.
