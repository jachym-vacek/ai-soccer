//! A single-Match environment for learning: Decision Steps, frame stacking,
//! Goal and Shaping Rewards, and automatic restart when a Match ends.
//!
//! Actions passed to [`Env::step`] are in each Player's mirrored frame (the
//! same frame as its Observation), so one Policy plays either Team.

use crate::observation::FrameStacks;
use crate::sim::Match;
use crate::{Action, Config};

/// What one [`Env::step`] reports besides Observations and rewards.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepOutcome {
    /// The Match ended; a new one has already started at Kickoff.
    pub done: bool,
    /// Goals scored during this Decision Step, [Home, Away], including
    /// those of a Match that ended on it.
    pub goals: [u32; 2],
}

#[derive(Clone, Debug)]
pub struct Env {
    m: Match,
    /// Every Player's stacked Observation.
    stacks: FrameStacks,
    shaping_scale: f32,
    world_actions: Vec<Action>,
    /// Per Player, its distance to the Ball before the current Tick.
    dist_before: Vec<f32>,
}

impl Env {
    pub fn new(config: &Config) -> Env {
        Env::with_seed(config, 0)
    }

    /// `seed` drives the Kickoff jitter of this Env's Matches.
    pub fn with_seed(config: &Config, seed: u64) -> Env {
        let m = Match::with_seed(config, seed);
        let p = m.players.len();
        Env {
            stacks: FrameStacks::new(&m),
            shaping_scale: 1.0,
            world_actions: vec![Action::IDLE; p],
            dist_before: vec![0.0; p],
            m,
        }
    }

    pub fn config(&self) -> &Config {
        &self.m.config
    }

    /// The simulation State of the current Match.
    pub fn state(&self) -> &Match {
        &self.m
    }
    pub fn state_mut(&mut self) -> &mut Match {
        &mut self.m
    }

    /// Multiplier on every Shaping Reward weight, for annealing during training.
    pub fn set_shaping_scale(&mut self, scale: f32) {
        self.shaping_scale = scale;
    }

    /// Start a new Match at Kickoff and write its first stacked Observations.
    pub fn reset(&mut self, obs: &mut [f32]) {
        self.m.restart();
        self.stacks.reset(&self.m);
        self.stacks.write_all(obs);
    }

    /// Apply `actions` (one per Player, mirrored frame) for one Decision Step.
    /// Writes stacked Observations and per-Player rewards, and reports the
    /// Goals scored. When the Match ended, a new Match has already started
    /// and `obs` holds its first Observations.
    pub fn step(&mut self, actions: &[Action], obs: &mut [f32], rew: &mut [f32]) -> StepOutcome {
        let n = self.m.players.len();
        assert_eq!(actions.len(), n);
        assert_eq!(rew.len(), n);
        for ((w, a), p) in self
            .world_actions
            .iter_mut()
            .zip(actions)
            .zip(&self.m.players)
        {
            *w = p.team.to_world(*a);
        }
        rew.fill(0.0);
        let rw = &self.m.config.rewards;
        let ph = &self.m.config.physics;
        let w_prox = rw.ball_proximity * self.shaping_scale
            / (ph.pitch_width * ph.pitch_width + ph.pitch_height * ph.pitch_height).sqrt();
        let w_prog = rw.ball_progress * self.shaping_scale / ph.pitch_width;
        let w_kick = rw.kick * self.shaping_scale;
        let w_goal = rw.goal;

        let mut out = StepOutcome::default();
        for _ in 0..self.m.config.rules.decision_interval_ticks {
            let ball_before = self.m.ball.pos;
            for (d, p) in self.dist_before.iter_mut().zip(&self.m.players) {
                *d = (self.m.ball.pos - p.body.pos).length();
            }
            let ev = self.m.tick(&self.world_actions);
            for (i, (r, p)) in rew.iter_mut().zip(&self.m.players).enumerate() {
                if ev.kicked(i) {
                    *r += w_kick;
                }
                if let Some(team) = ev.goal {
                    *r += if team == p.team { w_goal } else { -w_goal };
                }
                if !ev.kickoff() {
                    let d = (self.m.ball.pos - p.body.pos).length();
                    *r += w_prox * (self.dist_before[i] - d);
                    *r += w_prog * (self.m.ball.pos.x - ball_before.x) * p.team.attack_sign();
                }
            }
            if let Some(team) = ev.goal {
                out.goals[team.index()] += 1;
            }
            if ev.match_over {
                out.done = true;
                break;
            }
        }
        if out.done {
            self.reset(obs);
        } else {
            self.stacks.push(&self.m);
            self.stacks.write_all(obs);
        }
        out
    }
}
