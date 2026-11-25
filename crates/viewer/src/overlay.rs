//! Ray visualisation data, read from the Player's actual Observation so the
//! overlay shows exactly what the Agent perceives (including Occlusion).

use soccer_core::observation::RayKind;
use soccer_core::{Match, Vec2};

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

/// The Rays of `player` as its Observation reports them, each with its hits
/// nearest first (for drawing).
pub fn ray_overlay(m: &Match, player: usize) -> Vec<RayView> {
    m.ray_readings(player)
        .into_iter()
        .map(|r| {
            let mut hits: Vec<RayHit> = RayKind::ALL
                .into_iter()
                .filter_map(|kind| {
                    let distance = r.distance[kind as usize]?;
                    Some(RayHit { kind, distance })
                })
                .collect();
            hits.sort_by(|a, b| a.distance.total_cmp(&b.distance));
            RayView {
                dir: r.dir,
                half_width: r.half_width,
                hits,
            }
        })
        .collect()
}
