//! The Agents a Team can be given in the Viewer's picker.

use crate::runs::checkpoints_in;
use soccer_core::agents::{Rng, random_action, scripted_bot_action};
use soccer_core::observation::FrameStack;
use soccer_core::policy::Policy;
use soccer_core::{Action, Match, Team};
use std::path::PathBuf;

/// One entry of the per-Team Agent picker.
#[derive(Clone, Debug, PartialEq)]
pub enum AgentChoice {
    ScriptedBot,
    Random,
    Human,
    /// A fixed Checkpoint `name` (e.g. `ckpt_000100`) of the run in `run`.
    Checkpoint {
        run: PathBuf,
        name: String,
    },
    /// The newest Checkpoint of the run in `run`, reloaded as new ones appear.
    FollowLatest {
        run: PathBuf,
    },
}

impl AgentChoice {
    /// The non-learning Agents that are always available.
    pub fn builtins() -> Vec<AgentChoice> {
        vec![
            AgentChoice::ScriptedBot,
            AgentChoice::Random,
            AgentChoice::Human,
        ]
    }

    pub fn label(&self) -> String {
        match self {
            AgentChoice::ScriptedBot => "Scripted Bot".into(),
            AgentChoice::Random => "Random".into(),
            AgentChoice::Human => "Human".into(),
            AgentChoice::Checkpoint { name, .. } => name.clone(),
            AgentChoice::FollowLatest { run } => {
                let run = run.file_name().unwrap_or_default().to_string_lossy();
                format!("Latest of {run}")
            }
        }
    }
}

/// A running Agent: decides an Action for one Player on a Decision Step.
pub(crate) trait Agent {
    /// The Action for `player`, in the world frame. `human` is the Action
    /// currently requested by the Human's keyboard/gamepad (world frame).
    fn act(&mut self, m: &Match, player: usize, human: Action) -> Action;

    /// Look for a newer Checkpoint (follow-latest only).
    fn refresh(&mut self) {}

    /// The Checkpoint currently being played, if any.
    fn checkpoint(&self) -> Option<String> {
        None
    }

    /// Why the Agent cannot play properly right now, if it cannot.
    fn problem(&self) -> Option<String> {
        None
    }
}

/// Convert an Action from a Player's mirrored frame to the world frame.
fn to_world(m: &Match, player: usize, a: Action) -> Action {
    match m.players[player].team {
        Team::Home => a,
        Team::Away => a.mirrored(),
    }
}

struct ScriptedBot;
impl Agent for ScriptedBot {
    fn act(&mut self, m: &Match, player: usize, _: Action) -> Action {
        to_world(m, player, scripted_bot_action(m, player))
    }
}

struct RandomAgent(Rng);
impl Agent for RandomAgent {
    fn act(&mut self, m: &Match, player: usize, _: Action) -> Action {
        to_world(m, player, random_action(&mut self.0))
    }
}

/// The Human controls the Team's first Player; teammates use the Scripted Bot.
struct Human;
impl Agent for Human {
    fn act(&mut self, m: &Match, player: usize, human: Action) -> Action {
        let first = m
            .players
            .iter()
            .position(|p| p.team == m.players[player].team);
        if first == Some(player) {
            human
        } else {
            ScriptedBot.act(m, player, human)
        }
    }
}

/// A Policy loaded from a Checkpoint, sampling Actions as in training. Each
/// Player keeps its own frame stack, like the training environment.
struct CheckpointAgent {
    /// `Some` for follow-latest: the run to watch.
    follow: Option<PathBuf>,
    loaded: Option<(String, Policy)>,
    /// Per Player: its frame stack and the Tick it was last updated on.
    stacks: Vec<Option<(FrameStack, u32)>>,
    rng: Rng,
    mismatch: Option<String>,
    load_error: Option<String>,
}

impl CheckpointAgent {
    fn new(follow: Option<PathBuf>, loaded: Option<(String, Policy)>, seed: u64) -> Self {
        CheckpointAgent {
            follow,
            loaded,
            stacks: vec![],
            rng: Rng::new(seed),
            mismatch: None,
            load_error: None,
        }
    }

    fn observation(&mut self, m: &Match, player: usize) -> &[f32] {
        if self.stacks.len() < m.players.len() {
            self.stacks.resize(m.players.len(), None);
        }
        let slot = &mut self.stacks[player];
        match slot {
            // Same Match, later Decision Step: shift in the current frame.
            Some((stack, tick)) if m.ticks > *tick => {
                stack.push(m, player);
                *tick = m.ticks;
            }
            // First decision, or a new Match started (the clock went back).
            _ => *slot = Some((FrameStack::new(m, player), m.ticks)),
        }
        slot.as_ref().unwrap().0.observation()
    }
}

impl Agent for CheckpointAgent {
    fn act(&mut self, m: &Match, player: usize, _: Action) -> Action {
        let obs = self.observation(m, player).to_vec();
        let Some((_, policy)) = &self.loaded else {
            return Action::IDLE;
        };
        if obs.len() != policy.obs_len() {
            self.mismatch = Some(format!(
                "The Checkpoint expects Observations of length {}, but the current \
                 sensor settings give {}: reset the settings to the run's.",
                policy.obs_len(),
                obs.len()
            ));
            return Action::IDLE;
        }
        self.mismatch = None;
        to_world(m, player, policy.sample_action(&obs, &mut self.rng))
    }

    fn refresh(&mut self) {
        let Some(run) = &self.follow else { return };
        let Some(latest) = checkpoints_in(run).pop() else {
            return;
        };
        if self.loaded.as_ref().map(|(n, _)| n) == Some(&latest.name) {
            return;
        }
        match Policy::load(&latest.path) {
            Ok(p) => {
                self.loaded = Some((latest.name, p));
                self.load_error = None;
            }
            Err(e) => self.load_error = Some(e),
        }
    }

    fn checkpoint(&self) -> Option<String> {
        self.loaded.as_ref().map(|(n, _)| n.clone())
    }

    fn problem(&self) -> Option<String> {
        if self.loaded.is_none() {
            return Some(
                self.load_error
                    .clone()
                    .unwrap_or_else(|| "Waiting for the run's first Checkpoint.".into()),
            );
        }
        self.mismatch.clone().or_else(|| self.load_error.clone())
    }
}

pub(crate) fn build(choice: &AgentChoice, seed: u64) -> Result<Box<dyn Agent>, String> {
    Ok(match choice {
        AgentChoice::ScriptedBot => Box::new(ScriptedBot),
        AgentChoice::Random => Box::new(RandomAgent(Rng::new(seed))),
        AgentChoice::Human => Box::new(Human),
        AgentChoice::Checkpoint { run, name } => {
            let path = run.join("checkpoints").join(format!("{name}.policy.bin"));
            let policy = Policy::load(path)?;
            Box::new(CheckpointAgent::new(
                None,
                Some((name.clone(), policy)),
                seed,
            ))
        }
        AgentChoice::FollowLatest { run } => {
            let mut a = CheckpointAgent::new(Some(run.clone()), None, seed);
            a.refresh();
            Box::new(a)
        }
    })
}
