//! Batched environment: N independent Matches stepped in parallel (rayon),
//! reading and writing flat, contiguous buffers so callers (e.g. numpy) can
//! share memory with it.
//!
//! Buffer layouts, row-major:
//! - observations: `[n_matches, players_per_match, observation_len]` f32
//! - rewards:      `[n_matches, players_per_match]` f32
//! - dones:        `[n_matches]` bool
//! - goals:        `[n_matches, 2]` u32 (Home, Away), scored this Decision Step
//! - actions:      `[n_matches, players_per_match]` [`Action`], or
//!   `[n_matches, players_per_match, 2]` i64 (movement index, kick 0/1)

use rayon::prelude::*;

use crate::agents::{Rng, random_action, scripted_bot_action};
use crate::observation::observation_len;
use crate::{Action, Config, Env};

pub struct BatchEnv {
    envs: Vec<Env>,
    rngs: Vec<Rng>,
    actions: Vec<Action>,
    players: usize,
    obs_len: usize,
}

impl BatchEnv {
    /// `seed` drives the batch's Random Agents and Kickoff jitter, so the
    /// same seed and Actions give identical trajectories.
    pub fn new(config: &Config, n_matches: usize, seed: u64) -> BatchEnv {
        let mut seeder = Rng::new(seed);
        BatchEnv {
            envs: (0..n_matches)
                .map(|_| Env::with_seed(config, seeder.next_u64()))
                .collect(),
            rngs: (0..n_matches)
                .map(|_| Rng::new(seeder.next_u64()))
                .collect(),
            actions: vec![Action::IDLE; n_matches * config.players_per_match()],
            players: config.players_per_match(),
            obs_len: observation_len(config),
        }
    }

    pub fn n_matches(&self) -> usize {
        self.envs.len()
    }
    pub fn players_per_match(&self) -> usize {
        self.players
    }
    pub fn observation_len(&self) -> usize {
        self.obs_len
    }
    pub fn envs(&self) -> &[Env] {
        &self.envs
    }
    pub fn envs_mut(&mut self) -> &mut [Env] {
        &mut self.envs
    }

    pub fn set_shaping_scale(&mut self, scale: f32) {
        for e in &mut self.envs {
            e.set_shaping_scale(scale);
        }
    }

    pub fn reset(&mut self, obs: &mut [f32]) {
        let per = self.players * self.obs_len;
        assert_eq!(obs.len(), self.envs.len() * per);
        self.envs
            .par_iter_mut()
            .zip(obs.par_chunks_mut(per))
            .for_each(|(e, o)| e.reset(o));
    }

    pub fn step(
        &mut self,
        actions: &[Action],
        obs: &mut [f32],
        rew: &mut [f32],
        done: &mut [bool],
        goals: &mut [u32],
    ) {
        let (p, per) = (self.players, self.players * self.obs_len);
        let n = self.envs.len();
        assert_eq!(actions.len(), n * p);
        assert_eq!(obs.len(), n * per);
        assert_eq!(rew.len(), n * p);
        assert_eq!(done.len(), n);
        assert_eq!(goals.len(), 2 * n);
        self.envs
            .par_iter_mut()
            .zip(actions.par_chunks(p))
            .zip(obs.par_chunks_mut(per))
            .zip(rew.par_chunks_mut(p))
            .zip(done.par_iter_mut())
            .zip(goals.par_chunks_mut(2))
            .for_each(|(((((e, a), o), r), d), g)| {
                let s = e.step(a, o, r);
                *d = s.done;
                g.copy_from_slice(&s.goals);
            });
    }

    /// Like [`step`](Self::step), with Actions as (movement index, kick 0/1) pairs.
    pub fn step_indices(
        &mut self,
        actions: &[i64],
        obs: &mut [f32],
        rew: &mut [f32],
        done: &mut [bool],
        goals: &mut [u32],
    ) -> Result<(), String> {
        if actions.len() != 2 * self.actions.len() {
            return Err(format!(
                "expected {} action values ([n_matches, players, 2]), got {}",
                2 * self.actions.len(),
                actions.len()
            ));
        }
        let mut decoded = std::mem::take(&mut self.actions);
        for (i, (dst, pair)) in decoded
            .iter_mut()
            .zip(actions.as_chunks::<2>().0)
            .enumerate()
        {
            match Action::from_indices(pair[0], pair[1]) {
                Some(a) => *dst = a,
                None => {
                    self.actions = decoded;
                    return Err(format!("invalid action {pair:?} at flat index {i}"));
                }
            }
        }
        self.step(&decoded, obs, rew, done, goals);
        self.actions = decoded;
        Ok(())
    }

    /// Random Agent Actions for every Player (advances the batch's RNGs).
    pub fn random_actions(&mut self, out: &mut [Action]) {
        assert_eq!(out.len(), self.actions.len());
        for (rng, chunk) in self.rngs.iter_mut().zip(out.chunks_exact_mut(self.players)) {
            for a in chunk {
                *a = random_action(rng);
            }
        }
    }

    /// Scripted Bot Actions for every Player.
    pub fn scripted_bot_actions(&self, out: &mut [Action]) {
        assert_eq!(out.len(), self.actions.len());
        for (e, chunk) in self.envs.iter().zip(out.chunks_exact_mut(self.players)) {
            for (i, a) in chunk.iter_mut().enumerate() {
                *a = scripted_bot_action(e.state(), i);
            }
        }
    }
}
