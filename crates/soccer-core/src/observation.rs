//! Observation of one Player for one frame (docs/SPEC.md §3 "Observation").
//!
//! Everything is expressed in the Player's mirrored frame, in which its Team
//! attacks toward +x. Layout of one frame:
//!
//! ```text
//! [ray 0: wall, ball, teammate, opponent, own goal, opponent goal]
//! ...
//! [ray R-1: ...]
//! [body sense: vx / max_speed, vy / max_speed, ball in kick reach (0/1),
//!              remaining kick cooldown / full cooldown]
//! ```
//!
//! Ray k points at angle 2πk/R (ray 0 toward the opponent Goal, counter-
//! clockwise). Distances are measured from the Player's centre and divided by
//! `ray_max_range`; 1.0 means nothing of that kind within range.

use crate::sim::Match;
use crate::{Config, Vec2};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RayKind {
    Wall = 0,
    Ball = 1,
    Teammate = 2,
    Opponent = 3,
    OwnGoal = 4,
    OpponentGoal = 5,
}

pub const RAY_KINDS: usize = 6;
pub const BODY_SENSE_LEN: usize = 4;

/// Length of one Observation frame (before frame stacking).
pub fn frame_len(config: &Config) -> usize {
    config.sensors.rays as usize * RAY_KINDS + BODY_SENSE_LEN
}

/// Length of a stacked Observation as given to a Policy.
pub fn observation_len(config: &Config) -> usize {
    frame_len(config) * config.sensors.frame_stack as usize
}

/// Start a stacked Observation afresh: write `player`'s current frame into
/// every slot of `stacked` (len = `observation_len`).
pub fn fill_stack(m: &Match, player: usize, stacked: &mut [f32]) {
    let frame = frame_len(&m.config);
    let (first, rest) = stacked.split_at_mut(frame);
    m.observe(player, first);
    for chunk in rest.chunks_exact_mut(frame) {
        chunk.copy_from_slice(first);
    }
}

/// One Player's stacked Observation, built the same way [`crate::Env`] builds
/// it: at the start every slot holds the first frame; each Decision Step drops
/// the oldest frame and appends the current one. Frames are oldest first.
#[derive(Clone, Debug)]
pub struct FrameStack {
    frame: usize,
    stacked: Vec<f32>,
}

impl FrameStack {
    /// A stack filled with `player`'s current frame.
    pub fn new(m: &Match, player: usize) -> FrameStack {
        let frame = frame_len(&m.config);
        let mut stacked = vec![0.0; observation_len(&m.config)];
        fill_stack(m, player, &mut stacked);
        FrameStack { frame, stacked }
    }

    /// Drop the oldest frame and append `player`'s current one. If the
    /// Observation layout changed (new sensor config), start afresh.
    pub fn push(&mut self, m: &Match, player: usize) {
        if self.stacked.len() != observation_len(&m.config) || self.frame != frame_len(&m.config) {
            *self = FrameStack::new(m, player);
            return;
        }
        self.stacked.copy_within(self.frame.., 0);
        let start = self.stacked.len() - self.frame;
        m.observe(player, &mut self.stacked[start..]);
    }

    /// The stacked Observation, as given to a Policy.
    pub fn observation(&self) -> &[f32] {
        &self.stacked
    }
}

pub(crate) fn ray_directions(rays: u32) -> Vec<Vec2> {
    (0..rays)
        .map(|k| {
            let a = std::f64::consts::TAU * k as f64 / rays as f64;
            Vec2::new(a.cos() as f32, a.sin() as f32)
        })
        .collect()
}

/// Distance along unit ray `d` from `o` to a circle, if it hits.
#[inline]
fn ray_circle(o: Vec2, d: Vec2, c: Vec2, r: f32) -> Option<f32> {
    let oc = c - o;
    let b = oc.dot(d);
    let c2 = oc.length_sq() - r * r;
    if c2 <= 0.0 {
        return Some(0.0); // origin inside the circle
    }
    if b <= 0.0 {
        return None;
    }
    let disc = b * b - c2;
    if disc < 0.0 {
        None
    } else {
        Some(b - disc.sqrt())
    }
}

impl Match {
    /// Write one Observation frame for `player` into `out` (len = `frame_len`).
    pub fn observe(&self, player: usize, out: &mut [f32]) {
        let cfg = &self.config;
        let ph = &cfg.physics;
        let sn = &cfg.sensors;
        assert_eq!(out.len(), frame_len(cfg));
        let me = &self.players[player];
        let s = me.team.attack_sign();
        let to_frame = |v: Vec2| Vec2::new(v.x * s, v.y);
        let o = to_frame(me.body.pos);
        let ball = to_frame(self.ball.pos);
        let (hw, hh, gh) = (
            ph.pitch_width / 2.0,
            ph.pitch_height / 2.0,
            ph.goal_width / 2.0,
        );
        let inv_range = 1.0 / sn.ray_max_range;

        // Other Players in the mirrored frame, tagged teammate or opponent.
        let mut others = [(Vec2::ZERO, false); 64];
        let mut n_others = 0;
        for (i, p) in self.players.iter().enumerate() {
            if i != player {
                others[n_others] = (to_frame(p.body.pos), p.team == me.team);
                n_others += 1;
            }
        }
        let others = &others[..n_others];

        for (k, &d) in self.ray_dirs.iter().enumerate() {
            let mut hit = [f32::INFINITY; RAY_KINDS];
            // Pitch boundary: the Player is always inside the rectangle.
            let tx = if d.x > 0.0 {
                (hw - o.x) / d.x
            } else if d.x < 0.0 {
                (-hw - o.x) / d.x
            } else {
                f32::INFINITY
            };
            let ty = if d.y > 0.0 {
                (hh - o.y) / d.y
            } else if d.y < 0.0 {
                (-hh - o.y) / d.y
            } else {
                f32::INFINITY
            };
            if tx < ty {
                let y = o.y + tx * d.y;
                let kind = if y.abs() > gh {
                    RayKind::Wall
                } else if d.x > 0.0 {
                    RayKind::OpponentGoal
                } else {
                    RayKind::OwnGoal
                };
                hit[kind as usize] = tx;
            } else {
                hit[RayKind::Wall as usize] = ty;
            }
            if let Some(t) = ray_circle(o, d, ball, ph.ball_radius) {
                hit[RayKind::Ball as usize] = t;
            }
            for &(c, mate) in others {
                if let Some(t) = ray_circle(o, d, c, ph.player_radius) {
                    let kind = if mate {
                        RayKind::Teammate
                    } else {
                        RayKind::Opponent
                    } as usize;
                    hit[kind] = hit[kind].min(t);
                }
            }
            let nearest = hit.iter().copied().fold(f32::INFINITY, f32::min);
            let slot = &mut out[k * RAY_KINDS..(k + 1) * RAY_KINDS];
            for (dst, &t) in slot.iter_mut().zip(&hit) {
                let visible = !sn.occlusion || t <= nearest;
                *dst = if visible {
                    (t * inv_range).min(1.0)
                } else {
                    1.0
                };
            }
        }

        let b = &mut out[sn.rays as usize * RAY_KINDS..];
        let v = to_frame(me.body.vel) * (1.0 / ph.player_max_speed);
        let full_cooldown = cfg.kick_cooldown_ticks().max(1) as f32;
        b[0] = v.x;
        b[1] = v.y;
        b[2] = if self.ball_in_kick_reach(player) {
            1.0
        } else {
            0.0
        };
        b[3] = me.kick_cooldown as f32 / full_cooldown;
    }
}
