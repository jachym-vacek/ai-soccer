//! The Agents a Team can be given in the Viewer's picker.

use soccer_core::agents::{Rng, random_action, scripted_bot_action};
use soccer_core::{Action, Match, Team};

/// One entry of the per-Team Agent picker.
///
/// Extend with a `Checkpoint { .. }` variant (Milestone 4) and list the
/// available Checkpoints next to [`AgentChoice::builtins`] in the picker.
#[derive(Clone, Debug, PartialEq)]
pub enum AgentChoice {
    ScriptedBot,
    Random,
    Human,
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
        }
    }
}

/// A running Agent: decides an Action for one Player on a Decision Step.
pub(crate) trait Agent {
    /// The Action for `player`, in the world frame. `human` is the Action
    /// currently requested by the Human's keyboard/gamepad (world frame).
    fn act(&mut self, m: &Match, player: usize, human: Action) -> Action;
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

pub(crate) fn build(choice: &AgentChoice, seed: u64) -> Box<dyn Agent> {
    match choice {
        AgentChoice::ScriptedBot => Box::new(ScriptedBot),
        AgentChoice::Random => Box::new(RandomAgent(Rng::new(seed))),
        AgentChoice::Human => Box::new(Human),
    }
}
