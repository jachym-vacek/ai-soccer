//! Ray visualisation data, read from the Player's actual Observation so the
//! overlay shows exactly what the Agent perceives (including Occlusion).

use soccer_core::observation::{RAY_KINDS, RayKind, frame_len};
use soccer_core::{Match, Vec2};

const KINDS: [RayKind; RAY_KINDS] = [
    RayKind::Wall,
    RayKind::Ball,
    RayKind::Teammate,
    RayKind::Opponent,
    RayKind::OwnGoal,
    RayKind::OpponentGoal,
];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayHit {
    pub kind: RayKind,
    /// Metres from the Player's centre.
    pub distance: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RayView {
    /// Unit direction in the world frame.
    pub dir: Vec2,
    /// Everything this Ray reports within range, nearest first. With
    /// Occlusion on this is at most the first thing hit.
    pub hits: Vec<RayHit>,
}

/// The Rays of `player` as its Observation reports them.
pub fn ray_overlay(m: &Match, player: usize) -> Vec<RayView> {
    let sn = &m.config.sensors;
    let mut frame = vec![0.0; frame_len(&m.config)];
    m.observe(player, &mut frame);
    let s = m.players[player].team.attack_sign();
    (0..sn.rays as usize)
        .map(|k| {
            let a = std::f64::consts::TAU * k as f64 / sn.rays as f64;
            let dir = Vec2::new(a.cos() as f32 * s, a.sin() as f32);
            let slot = &frame[k * RAY_KINDS..(k + 1) * RAY_KINDS];
            let mut hits: Vec<RayHit> = KINDS
                .iter()
                .zip(slot)
                .filter(|&(_, &v)| v < 1.0)
                .map(|(&kind, &v)| RayHit {
                    kind,
                    distance: v * sn.ray_max_range,
                })
                .collect();
            hits.sort_by(|a, b| a.distance.total_cmp(&b.distance));
            RayView { dir, hits }
        })
        .collect()
}
