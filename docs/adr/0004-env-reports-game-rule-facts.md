# The Env reports game-rule facts; Python never re-derives them

Every game-rule fact the Python side needs comes from the Rust Env or its bindings. This covers Goals scored in a Decision Step, Decision Steps per Match, and the tick rate. Python does not recompute any of them from config values or rewards. Three times a Python copy of a Rust rule drifted from the real one:
- the tick rate was duplicated (a45282d)
- Goals scored on a Match-ending Decision Step were miscounted (5ef176e)
- Python's Decision Steps per Match skipped Rust's rounding and its mid-Decision-Step Match end

So `BatchEnv.step` returns the Goals per side for that Decision Step, and `BatchEnv.decision_steps_per_match` gives the Match length.

## Considered Options

- **Accessors read after `step`** (`scores()` before and after, `previous_scores()`): the caller has to remember the call order, and that order is where the 5ef176e bug lived.
- **Inferring Goals from the Goal Reward**: this needs Shaping set to 0 and `rewards.goal > 0`. It also loses Goals when both Teams score in one Decision Step, or when one Team scores twice.
