# ai-soccer

Neural-network agents that learn to play top-down 2D soccer against each other through self-play, starting at 1v1 and growing to larger teams.

## The game

**Pitch**:
The enclosed rectangular playing area, bounded by walls on all sides except the goal mouths.
_Avoid_: Field, arena, map

**Goal**:
The opening at each short end of the Pitch; the Ball fully crossing its line scores for the attacking side.

**Ball**:
The single circular object both sides try to put into the opponent's Goal.

**Player**:
A circular body on the Pitch belonging to one Team.
_Avoid_: Agent (an Agent is the brain, not the body), bot, unit

**Team**:
The set of Players on one side. Each Match has exactly two, called Home and Away.
_Avoid_: Side, squad

**Kick**:
A Player action that, when the Ball is within reach, imparts an impulse to the Ball away from the Player.

**Kickoff**:
The reset state at the start of a Match and after every Goal: Ball at centre and Players in mirrored starting positions, all of them nudged by a small random amount so neither side starts as an exact mirror of the other.

**Match**:
One game between two Teams, from the first Kickoff until time runs out.
_Avoid_: Game, round

**Score**:
The number of Goals each Team has scored in the current Match, as (Home, Away).

**Stalemate Reset**:
A return to Kickoff triggered when the Ball has barely moved for a configured duration.

**Rule Switch**:
An optional game rule that can be turned on or off per experiment without changing the code.
_Avoid_: Mode, variant

**Tick**:
One fixed step of the physics simulation.
_Avoid_: Frame

**Decision Step**:
A Tick on which Agents choose a new Action; Agents act only every few Ticks and repeat their Action in between.
_Avoid_: Turn, step

## Learning

**Agent**:
The decision-maker that controls a Player, typically a Policy; may also be a Scripted Bot or a Human.
_Avoid_: AI, bot, model

**Policy**:
The neural network that maps an Observation to an Action.
_Avoid_: Model, brain, net

**Observation**:
What a Player perceives on one decision step, always expressed as if its Team attacks to the right.
_Avoid_: State (the State is the full truth of the simulation), input

**Ray**:
One sensor cast from a Player in a fixed direction, reporting the distance to the nearest thing of each kind (wall, Ball, teammate, opponent, own Goal, opponent Goal) that it sees. Depending on the sensor setting, a Ray is a thin line or a wedge covering its whole share of the full circle, so that a Ball between neighbouring lines is not lost.
_Avoid_: Sensor, beam, raycast

**Occlusion**:
The perception setting under which nearer things hide farther ones behind them: a thing is hidden from a Ray when nearer things cover all of it within that Ray. When off, Rays see through everything.

**Body Sense**:
The part of an Observation that a Player knows about itself without Rays: its own velocity, whether the Ball is within Kick reach, and its remaining Kick cooldown.
_Avoid_: Proprioception, self-state

**Action**:
What an Agent chooses on one decision step: one of nine movement options (eight directions or stand still) plus whether to Kick.
_Avoid_: Command, control

**Self-play**:
Training a Policy by having it play Matches against copies of itself, current or past.

**Checkpoint**:
A saved, frozen snapshot of a Policy at some point in training.
_Avoid_: Save, snapshot, version

**Run**:
One training of a Policy from an experiment config, and the folder it writes: the frozen config, its Checkpoints, their Ratings and the training logs.
_Avoid_: Experiment (the config a Run is started from), job

**Goal Reward**:
The reward of +1 for scoring and −1 for conceding; the only reward that defines what a good Policy is.

**Shaping Reward**:
A small, configurable hint reward (e.g. being near the Ball) that guides early learning and fades to zero over training.
_Avoid_: Bonus, auxiliary reward

**Opponent Pool**:
The collection of past Checkpoints that the learning Policy is matched against during Self-play.
_Avoid_: League, population

**Lineup**:
Which Agent plays each Team in each Match of a batch. It gathers each Agent's Observations, collects their Actions, and tells which Players' samples belong to the learning Policy.
_Avoid_: Seating, assignment

**Rating**:
An Elo score for each Checkpoint, measuring its strength relative to the others.
_Avoid_: Score (a Score is goals in a Match), rank

**Scripted Bot**:
A hand-written, non-learning Agent used as a baseline opponent.
_Avoid_: Heuristic AI, dummy

**Viewer**:
The desktop application for watching Matches between Checkpoints, tweaking settings, and letting a Human play.
_Avoid_: Visualizer, renderer, GUI

**Human**:
A person controlling one Player in the Viewer via keyboard or gamepad.
