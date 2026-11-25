//! Ray visualisation data, read from the Player's actual Observation so the
//! overlay shows exactly what the Agent perceives (including Occlusion).

use soccer_core::observation::{RAY_KINDS, RayKind, frame_len};
use soccer_core::{Match, RayShape, Vec2};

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
    /// Half the angle the Ray covers, in radians: 0 for a line Ray,
    /// π / rays for a sector Ray.
    pub half_width: f32,
    /// Everything this Ray reports within range, nearest first. With
    /// Occlusion on this is at most the first thing hit.
    pub hits: Vec<RayHit>,
}

/// The Rays of `player` as its Observation reports them.
pub fn ray_overlay(m: &Match, player: usize) -> Vec<RayView> {
    let sn = &m.config().sensors;
    let mut frame = vec![0.0; frame_len(m.config())];
    m.observe(player, &mut frame);
    let s = m.players[player].team.attack_sign();
    let half_width = match sn.ray_shape {
        RayShape::Line => 0.0,
        RayShape::Sector => std::f32::consts::PI / sn.rays as f32,
    };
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
            RayView {
                dir,
                half_width,
                hits,
            }
        })
        .collect()
}
