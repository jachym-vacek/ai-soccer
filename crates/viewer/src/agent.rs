//! The Agents a Team can be given in the Viewer's picker.

use crate::runs::checkpoints_in;
use soccer_core::agents::{Rng, random_action, scripted_bot_action};
use soccer_core::observation::ObservationSpec;
use soccer_core::policy::Policy;
use soccer_core::{Action, Match};
use std::path::PathBuf;

/// One entry of the per-Team Agent picker.
#[derive(Clone, Debug, PartialEq)]
pub enum AgentChoice {
    ScriptedBot,
    Random,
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
    /// The non-learning Agents that are always available to play a whole
    /// Team. The Human is picked separately: it takes over one Player of a
    /// Team whose other Players keep that Team's Agent (see
    /// `Session::set_human`).
    pub fn builtins() -> Vec<AgentChoice> {
        vec![AgentChoice::ScriptedBot, AgentChoice::Random]
    }

    pub fn label(&self) -> String {
        match self {
            AgentChoice::ScriptedBot => "Scripted Bot".into(),
            AgentChoice::Random => "Random".into(),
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
    /// The Action for `player`, in its mirrored frame (like a Policy's),
    /// given its stacked Observation `obs`.
    fn act(&mut self, m: &Match, player: usize, obs: &[f32]) -> Action;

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

    /// Why the Agent may be playing badly although it plays, if it may.
    fn warning(&self) -> Option<String> {
        None
    }
}

struct ScriptedBot;
impl Agent for ScriptedBot {
    fn act(&mut self, m: &Match, player: usize, _obs: &[f32]) -> Action {
        scripted_bot_action(m, player)
    }
}

struct RandomAgent(Rng);
impl Agent for RandomAgent {
    fn act(&mut self, _m: &Match, _player: usize, _obs: &[f32]) -> Action {
        random_action(&mut self.0)
    }
}

/// A Policy loaded from a Checkpoint, sampling Actions as in training.
struct CheckpointAgent {
    /// `Some` for follow-latest: the run to watch.
    follow: Option<PathBuf>,
    loaded: Option<(String, Policy)>,
    rng: Rng,
    mismatch: Option<String>,
    /// The current settings give Observations of the right length but a
    /// different meaning than the Checkpoint was trained on.
    misread: Option<String>,
    load_error: Option<String>,
}

impl CheckpointAgent {
    fn new(follow: Option<PathBuf>, loaded: Option<(String, Policy)>, seed: u64) -> Self {
        CheckpointAgent {
            follow,
            loaded,
            rng: Rng::new(seed),
            mismatch: None,
            misread: None,
            load_error: None,
        }
    }
}

impl Agent for CheckpointAgent {
    fn act(&mut self, m: &Match, _player: usize, obs: &[f32]) -> Action {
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
        self.misread = policy.observation_spec().and_then(|trained| {
            let now = ObservationSpec::of(m.config());
            if trained == &now {
                return None;
            }
            let why = trained.mismatch(&now)?;
            Some(format!(
                "The Checkpoint was trained on different Observations ({why}); \
                 it plays on, but may misread what it sees."
            ))
        });
        policy.sample_action(obs, &mut self.rng)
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

    fn warning(&self) -> Option<String> {
        self.misread.clone()
    }
}

pub(crate) fn build(choice: &AgentChoice, seed: u64) -> Result<Box<dyn Agent>, String> {
    Ok(match choice {
        AgentChoice::ScriptedBot => Box::new(ScriptedBot),
        AgentChoice::Random => Box::new(RandomAgent(Rng::new(seed))),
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
