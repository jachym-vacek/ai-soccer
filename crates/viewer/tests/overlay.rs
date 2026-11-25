use soccer_core::observation::RayKind;
use soccer_core::{Config, Match, Vec2};
use viewer::ray_overlay;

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

fn kinds(m: &Match, player: usize, ray: usize) -> Vec<RayKind> {
    ray_overlay(m, player)[ray]
        .hits
        .iter()
        .map(|h| h.kind)
        .collect()
}

#[test]
fn with_occlusion_a_ray_shows_only_the_first_thing_it_hits() {
    let m = lined_up(true);
    let rays = ray_overlay(&m, 0);
    assert_eq!(rays.len(), 32);
    assert_eq!(rays[0].dir, Vec2::new(1.0, 0.0));
    assert_eq!(kinds(&m, 0, 0), [RayKind::Opponent]);
    let hit = rays[0].hits[0];
    assert!((hit.distance - 1.5).abs() < 1e-4, "{}", hit.distance);
}

#[test]
fn without_occlusion_a_ray_sees_through_to_everything_behind() {
    let m = lined_up(false);
    assert_eq!(
        kinds(&m, 0, 0),
        [RayKind::Opponent, RayKind::Ball, RayKind::OpponentGoal]
    );
}

#[test]
fn rays_are_drawn_in_the_world_frame_for_the_away_team() {
    let m = lined_up(true);
    let rays = ray_overlay(&m, 1);
    // Away attacks −x, so its ray 0 points at world −x and first meets the Home Player.
    assert_eq!(rays[0].dir, Vec2::new(-1.0, 0.0));
    assert_eq!(kinds(&m, 1, 0), [RayKind::Opponent]);
    assert_eq!(kinds(&m, 1, 16), [RayKind::Ball]);
}

#[test]
fn sector_rays_report_their_wedge_width_and_line_rays_none() {
    let mut m = lined_up(true);
    assert!(ray_overlay(&m, 0).iter().all(|r| r.half_width == 0.0));
    let mut sector = m.config().clone();
    sector.sensors.ray_shape = soccer_core::RayShape::Sector;
    m.set_config(sector).unwrap();
    let rays = ray_overlay(&m, 0);
    let half = std::f32::consts::PI / 32.0;
    assert!(rays.iter().all(|r| (r.half_width - half).abs() < 1e-6));
    assert_eq!(kinds(&m, 0, 0)[0], RayKind::Opponent);
}
