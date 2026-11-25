//! Decoded Ray readings: what each Ray of a Player's Observation reports.

use soccer_core::observation::{RAY_KINDS, RayKind};
use soccer_core::{Config, Match, RayShape, Vec2};

/// Home Player, then the Away Player, then the Ball, in a line along +x.
fn lined_up(occlusion: bool) -> Match {
    let mut c = Config::preset(1);
    c.sensors.occlusion = occlusion;
    let mut m = Match::new(&c);
    m.players[0].body.pos = Vec2::new(-4.0, 0.0);
    m.players[1].body.pos = Vec2::new(-2.0, 0.0);
    m.ball.pos = Vec2::ZERO;
    m
}

fn seen(m: &Match, player: usize, ray: usize) -> Vec<RayKind> {
    let r = &m.ray_readings(player)[ray];
    RayKind::ALL
        .into_iter()
        .filter(|&k| r.distance[k as usize].is_some())
        .collect()
}

#[test]
fn ray_kinds_are_listed_in_observation_order_with_their_names() {
    assert_eq!(RayKind::ALL.len(), RAY_KINDS);
    for (i, k) in RayKind::ALL.into_iter().enumerate() {
        assert_eq!(k as usize, i);
    }
    let names: Vec<&str> = RayKind::ALL.iter().map(|k| k.name()).collect();
    assert_eq!(
        names,
        [
            "wall",
            "ball",
            "teammate",
            "opponent",
            "own_goal",
            "opponent_goal"
        ]
    );
}

#[test]
fn a_reading_gives_the_distance_in_metres_to_what_the_ray_sees() {
    let m = lined_up(true);
    let rays = m.ray_readings(0);
    assert_eq!(rays.len(), 32);
    assert_eq!(rays[0].dir, Vec2::new(1.0, 0.0));
    assert_eq!(seen(&m, 0, 0), [RayKind::Opponent]);
    let d = rays[0].distance[RayKind::Opponent as usize].unwrap();
    assert!((d - 1.5).abs() < 1e-4, "{d}");
}

#[test]
fn without_occlusion_a_ray_reads_everything_in_range() {
    let m = lined_up(false);
    assert_eq!(
        seen(&m, 0, 0),
        [RayKind::Ball, RayKind::Opponent, RayKind::OpponentGoal]
    );
}

#[test]
fn directions_are_in_the_world_frame_for_the_away_team() {
    let m = lined_up(true);
    let rays = m.ray_readings(1);
    // Away attacks −x, so its Ray 0 points at world −x and meets the Home Player.
    assert_eq!(rays[0].dir, Vec2::new(-1.0, 0.0));
    assert_eq!(seen(&m, 1, 0), [RayKind::Opponent]);
    assert_eq!(seen(&m, 1, 16), [RayKind::Ball]);
}

#[test]
fn sector_rays_report_their_half_width_and_line_rays_none() {
    let mut m = lined_up(true);
    assert!(m.ray_readings(0).iter().all(|r| r.half_width == 0.0));
    let mut sector = m.config().clone();
    sector.sensors.ray_shape = RayShape::Sector;
    m.set_config(sector).unwrap();
    let half = std::f32::consts::PI / 32.0;
    assert!(
        m.ray_readings(0)
            .iter()
            .all(|r| (r.half_width - half).abs() < 1e-6)
    );
}

#[test]
fn readings_match_the_players_observation_frame() {
    let m = lined_up(false);
    let mut frame = vec![0.0; soccer_core::observation::frame_len(m.config())];
    m.observe(0, &mut frame);
    let range = m.config().sensors.ray_max_range;
    for (k, r) in m.ray_readings(0).iter().enumerate() {
        for kind in RayKind::ALL {
            let v = frame[k * RAY_KINDS + kind as usize];
            let want = (v < 1.0).then_some(v * range);
            assert_eq!(r.distance[kind as usize], want, "ray {k} {kind:?}");
        }
    }
}
