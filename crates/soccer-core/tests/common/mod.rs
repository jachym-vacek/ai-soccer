#![allow(dead_code)]
use soccer_core::{Action, Config, Match, Movement};

/// The preset without Kickoff jitter, so Kickoffs are exact mirror images.
pub fn config(team_size: u32) -> Config {
    let mut cfg = Config::preset(team_size);
    cfg.rules.kickoff_jitter = 0.0;
    cfg
}

pub fn idle(m: &Match) -> Vec<Action> {
    vec![Action::IDLE; m.players.len()]
}

/// Tick `n` times with everyone standing still; returns all events.
pub fn run_idle(m: &mut Match, n: usize) -> Vec<soccer_core::TickEvents> {
    (0..n)
        .map(|_| {
            let a = idle(m);
            m.tick(&a)
        })
        .collect()
}

pub fn act(movement: Movement, kick: bool) -> Action {
    Action { movement, kick }
}

pub fn approx(a: f32, b: f32, eps: f32) -> bool {
    (a - b).abs() <= eps
}
