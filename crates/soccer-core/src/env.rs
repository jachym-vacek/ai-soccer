//! A single-Match environment for learning: Decision Steps, frame stacking,
//! Goal and Shaping Rewards, and automatic restart when a Match ends.
//!
//! Actions passed to [`Env::step`] are in each Player's mirrored frame (the
//! same frame as its Observation), so one Policy plays either Team.

use crate::observation::{fill_stack, frame_len, observation_len};
use crate::sim::Match;
use crate::{Action, Config};

#[derive(Clone, Debug)]
pub struct Env {
    m: Match,
    /// Per Player, a ring of `frame_stack` frames. Read oldest first, it is
    /// the same stacked Observation as [`crate::observation::FrameStack`];
    /// a ring avoids shifting frames every Decision Step.
    frames: Vec<f32>,
    /// Ring index of the oldest frame.
    head: usize,
    shaping_scale: f32,
    world_actions: Vec<Action>,
    /// Per Player, its distance to the Ball before the current Tick.
    dist_before: Vec<f32>,
    /// Score of the Match the last reset replaced.
    previous_score: [u32; 2],
}

impl Env {
    pub fn new(config: &Config) -> Env {
        Env::with_seed(config, 0)
    }

    /// `seed` drives the Kickoff jitter of this Env's Matches.
    pub fn with_seed(config: &Config, seed: u64) -> Env {
        let m = Match::with_seed(config, seed);
        let p = m.players.len();
        let mut env = Env {
            frames: vec![0.0; p * observation_len(config)],
            head: 0,
            shaping_scale: 1.0,
            world_actions: vec![Action::IDLE; p],
            dist_before: vec![0.0; p],
            previous_score: [0, 0],
            m,
        };
        env.fill_frames();
        env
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

    /// Score [Home, Away] of the Match the last reset replaced, e.g. the
    /// final Score of the Match that just ended in [`Env::step`]. [0, 0]
    /// before any reset.
    pub fn previous_score(&self) -> [u32; 2] {
        self.previous_score
    }

    /// Start a new Match at Kickoff and write its first stacked Observations.
    pub fn reset(&mut self, obs: &mut [f32]) {
        self.previous_score = self.m.score;
        self.m.restart();
        self.fill_frames();
        self.write_obs(obs);
    }

    /// Apply `actions` (one per Player, mirrored frame) for one Decision Step.
    /// Writes stacked Observations and per-Player rewards; returns `true` when
    /// the Match ended, in which case a new Match has already started and
    /// `obs` holds its first Observations.
    pub fn step(&mut self, actions: &[Action], obs: &mut [f32], rew: &mut [f32]) -> bool {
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

        let mut done = false;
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
            if ev.match_over {
                done = true;
                break;
            }
        }
        if done {
            self.reset(obs);
        } else {
            self.push_frame();
            self.write_obs(obs);
        }
        done
    }

    fn stack(&self) -> (usize, usize) {
        (
            frame_len(&self.m.config),
            self.m.config.sensors.frame_stack as usize,
        )
    }

    fn fill_frames(&mut self) {
        let (f, k) = self.stack();
        self.head = 0;
        for p in 0..self.m.players.len() {
            fill_stack(&self.m, p, &mut self.frames[p * f * k..(p + 1) * f * k]);
        }
    }

    /// Overwrite the oldest frame with the current one.
    fn push_frame(&mut self) {
        let (f, k) = self.stack();
        let slot = self.head;
        for p in 0..self.m.players.len() {
            let start = p * f * k + slot * f;
            self.m.observe(p, &mut self.frames[start..start + f]);
        }
        self.head = (self.head + 1) % k;
    }

    fn write_obs(&self, obs: &mut [f32]) {
        let (f, k) = self.stack();
        assert_eq!(obs.len(), self.m.players.len() * f * k);
        for (ring, dst) in self
            .frames
            .chunks_exact(f * k)
            .zip(obs.chunks_exact_mut(f * k))
        {
            // Oldest first: ring[head..] then ring[..head].
            let split = self.head * f;
            let tail = f * k - split;
            dst[..tail].copy_from_slice(&ring[split..]);
            dst[tail..].copy_from_slice(&ring[..split]);
        }
    }
}
