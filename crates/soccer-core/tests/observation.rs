mod common;
use common::*;
use soccer_core::observation::{BODY_SENSE_LEN, RAY_KINDS, RayKind, frame_len};
use soccer_core::{Config, Match, RayShape, Vec2};

fn observe(m: &Match, player: usize) -> Vec<f32> {
    let mut out = vec![f32::NAN; frame_len(m.config())];
    m.observe(player, &mut out);
    out
}

fn ray(obs: &[f32], k: usize, kind: RayKind) -> f32 {
    obs[k * RAY_KINDS + kind as usize]
}

fn body(obs: &[f32], cfg: &Config) -> [f32; 4] {
    let o = cfg.sensors.rays as usize * RAY_KINDS;
    [obs[o], obs[o + 1], obs[o + 2], obs[o + 3]]
}

/// 1v1 Match with Home at `home`, Away at `away`, Ball at `ball`.
fn placed(cfg: &Config, home: Vec2, away: Vec2, ball: Vec2) -> Match {
    let mut m = Match::new(cfg);
    m.players[0].body.pos = home;
    m.players[1].body.pos = away;
    m.ball.pos = ball;
    m
}

#[test]
fn frame_has_six_kinds_per_ray_plus_body_sense() {
    let cfg = config(1);
    assert_eq!(RAY_KINDS, 6);
    assert_eq!(BODY_SENSE_LEN, 4);
    assert_eq!(frame_len(&cfg), 32 * 6 + 4);
    let obs = observe(&Match::new(&cfg), 0);
    assert!(
        obs.iter()
            .all(|v| v.is_finite() && (-1.0..=1.0).contains(v))
    );
}

#[test]
fn ray_zero_points_toward_the_opponent_goal_for_both_teams() {
    let cfg = config(1);
    let m = Match::new(&cfg); // Kickoff: Ball between the two Players.
    let max = cfg.sensors.ray_max_range;
    let expected = (cfg.rules.kickoff_distance - cfg.physics.ball_radius) / max;
    for p in 0..2 {
        let obs = observe(&m, p);
        assert!(
            approx(ray(&obs, 0, RayKind::Ball), expected, 1e-5),
            "player {p}"
        );
    }
}

#[test]
fn goals_are_seen_as_own_and_opponent_relative_to_the_team() {
    let cfg = config(1);
    let (hw, hh) = (
        cfg.physics.pitch_width / 2.0,
        cfg.physics.pitch_height / 2.0,
    );
    let max = cfg.sensors.ray_max_range;
    let r = cfg.sensors.rays as usize;
    // Both Players stand on the centre line, away from each other and the Ball.
    let m = placed(
        &cfg,
        Vec2::new(0.0, -1.0),
        Vec2::new(0.0, 1.0),
        Vec2::new(5.0, 6.0),
    );
    for p in 0..2 {
        let obs = observe(&m, p);
        assert!(approx(ray(&obs, 0, RayKind::OpponentGoal), hw / max, 1e-5));
        assert_eq!(ray(&obs, 0, RayKind::OwnGoal), 1.0);
        assert!(approx(ray(&obs, r / 2, RayKind::OwnGoal), hw / max, 1e-5));
        assert_eq!(ray(&obs, r / 2, RayKind::OpponentGoal), 1.0);
    }
    // Straight down from Home (y = −1) is a wall.
    let obs = observe(&m, 0);
    assert!(approx(
        ray(&obs, 3 * r / 4, RayKind::Wall),
        (hh - 1.0) / max,
        1e-5
    ));
}

#[test]
fn rays_report_nothing_seen_beyond_max_range() {
    let mut cfg = config(1);
    cfg.sensors.ray_max_range = 2.0;
    let m = placed(
        &cfg,
        Vec2::new(0.0, 0.0),
        Vec2::new(6.0, 0.0),
        Vec2::new(-6.0, 0.0),
    );
    let obs = observe(&m, 0);
    assert!(obs[..32 * RAY_KINDS].iter().all(|&v| v == 1.0));
}

#[test]
fn occlusion_hides_the_ball_behind_an_opponent() {
    let cfg = config(1);
    let max = cfg.sensors.ray_max_range;
    let m = placed(
        &cfg,
        Vec2::new(-4.0, 0.0),
        Vec2::new(0.0, 0.0),
        Vec2::new(3.0, 0.0),
    );
    let obs = observe(&m, 0);
    assert!(approx(
        ray(&obs, 0, RayKind::Opponent),
        (4.0 - 0.5) / max,
        1e-5
    ));
    for kind in [
        RayKind::Ball,
        RayKind::OpponentGoal,
        RayKind::Wall,
        RayKind::Teammate,
    ] {
        assert_eq!(ray(&obs, 0, kind), 1.0, "{kind:?} should be hidden");
    }
}

#[test]
fn without_occlusion_rays_see_through_everything() {
    let mut cfg = config(1);
    cfg.sensors.occlusion = false;
    let hw = cfg.physics.pitch_width / 2.0;
    let max = cfg.sensors.ray_max_range;
    let m = placed(
        &cfg,
        Vec2::new(-4.0, 0.0),
        Vec2::new(0.0, 0.0),
        Vec2::new(3.0, 0.0),
    );
    let obs = observe(&m, 0);
    assert!(approx(ray(&obs, 0, RayKind::Opponent), 3.5 / max, 1e-5));
    assert!(approx(
        ray(&obs, 0, RayKind::Ball),
        (7.0 - 0.25) / max,
        1e-5
    ));
    assert!(approx(
        ray(&obs, 0, RayKind::OpponentGoal),
        (hw + 4.0) / max,
        1e-5
    ));
    assert_eq!(ray(&obs, 0, RayKind::Teammate), 1.0);
}

#[test]
fn teammates_are_distinguished_from_opponents() {
    let cfg = config(2);
    let max = cfg.sensors.ray_max_range;
    let mut m = Match::new(&cfg);
    // Home 0 at origin, Home 1 right of it, Away 0 above it; Away 1 and Ball far away.
    m.players[0].body.pos = Vec2::ZERO;
    m.players[1].body.pos = Vec2::new(3.0, 0.0);
    m.players[2].body.pos = Vec2::new(0.0, 4.0);
    m.players[3].body.pos = Vec2::new(-8.0, -6.0);
    m.ball.pos = Vec2::new(8.0, -6.0);
    let obs = observe(&m, 0);
    assert!(approx(ray(&obs, 0, RayKind::Teammate), 2.5 / max, 1e-5));
    assert!(approx(ray(&obs, 8, RayKind::Opponent), 3.5 / max, 1e-5));
}

#[test]
fn body_sense_reports_mirrored_velocity_kick_reach_and_cooldown() {
    let cfg = config(1);
    let vmax = cfg.physics.player_max_speed;
    let mut m = placed(
        &cfg,
        Vec2::new(-3.0, 0.0),
        Vec2::new(5.0, 0.0),
        Vec2::new(5.8, 0.0),
    );
    m.players[0].body.vel = Vec2::new(3.0, -1.5);
    m.players[1].body.vel = Vec2::new(3.0, -1.5);
    m.players[1].kick_cooldown = cfg.kick_cooldown_ticks();
    let home = body(&observe(&m, 0), &cfg);
    let away = body(&observe(&m, 1), &cfg);
    assert_eq!(home, [3.0 / vmax, -1.5 / vmax, 0.0, 0.0]);
    // Away attacks left, so world +x is "backward" in its frame.
    assert_eq!(away, [-3.0 / vmax, -1.5 / vmax, 1.0, 1.0]);
}

/// The same situation with x mirrored and Teams swapped.
fn mirrored(m: &Match) -> Match {
    let mut out = m.clone();
    let n = m.config().players_per_team();
    for i in 0..2 * n {
        let src = &m.players[(i + n) % (2 * n)];
        out.players[i].body.pos = src.body.pos.mirror_x();
        out.players[i].body.vel = src.body.vel.mirror_x();
        out.players[i].kick_cooldown = src.kick_cooldown;
    }
    out.ball.pos = m.ball.pos.mirror_x();
    out.ball.vel = m.ball.vel.mirror_x();
    out
}

#[test]
fn observation_is_symmetric_under_mirroring_the_pitch_and_swapping_teams() {
    for (occlusion, shape) in [true, false]
        .into_iter()
        .flat_map(|o| [(o, RayShape::Line), (o, RayShape::Sector)])
    {
        let mut cfg = config(2);
        cfg.sensors.occlusion = occlusion;
        cfg.sensors.ray_shape = shape;
        let mut m = Match::new(&cfg);
        let spots = [(-5.0, 2.0), (1.0, -4.0), (3.0, 3.5), (-2.0, -1.0)];
        for (p, &(x, y)) in m.players.iter_mut().zip(&spots) {
            p.body.pos = Vec2::new(x, y);
            p.body.vel = Vec2::new(y * 0.3, x * 0.2);
        }
        m.players[1].kick_cooldown = 7;
        m.ball.pos = Vec2::new(2.2, 0.7);
        let mm = mirrored(&m);
        for i in 0..4 {
            assert_eq!(observe(&m, i), observe(&mm, (i + 2) % 4), "player {i}");
        }
    }
}

#[test]
fn kickoff_observations_are_identical_for_both_teams() {
    for team_size in [1, 2, 3] {
        let cfg = config(team_size);
        let m = Match::new(&cfg);
        let n = team_size as usize;
        for i in 0..n {
            assert_eq!(observe(&m, i), observe(&m, n + i));
        }
    }
}

/// Every Player's stacked Observation, oldest frame first.
fn stacked(stacks: &soccer_core::observation::FrameStacks, players: usize, n: usize) -> Vec<f32> {
    let mut out = vec![f32::NAN; players * n];
    for (p, o) in out.chunks_exact_mut(n).enumerate() {
        stacks.write_observation(p, o);
    }
    out
}

#[test]
fn frame_stacks_start_full_of_the_first_frame_then_keep_the_latest_oldest_first() {
    use soccer_core::observation::{FrameStacks, observation_len};
    use soccer_core::{Action, Movement};
    let mut cfg = config(1);
    cfg.sensors.frame_stack = 3;
    let (f, n) = (frame_len(&cfg), observation_len(&cfg));
    let mut m = Match::new(&cfg);
    let mut stacks = FrameStacks::new(&m);
    let mut history: Vec<[Vec<f32>; 2]> = vec![[observe(&m, 0), observe(&m, 1)]];
    for step in 0..8 {
        let got = stacked(&stacks, 2, n);
        for p in 0..2 {
            let newest: Vec<&Vec<f32>> = history.iter().rev().take(3).map(|h| &h[p]).collect();
            let mut want: Vec<f32> = vec![];
            for i in (0..3).rev() {
                want.extend(newest.get(i).copied().unwrap_or(newest[newest.len() - 1]));
            }
            assert_eq!(
                &got[p * n..(p + 1) * n],
                &want[..],
                "step {step}, player {p}"
            );
            assert_eq!(&got[p * n + 2 * f..(p + 1) * n], &observe(&m, p)[..]);
        }
        let mv = Movement::ALL[step % 9];
        for _ in 0..cfg.rules.decision_interval_ticks {
            m.tick(&[act(mv, step % 2 == 0), Action::IDLE]);
        }
        stacks.push(&m);
        history.push([observe(&m, 0), observe(&m, 1)]);
    }
    stacks.reset(&m);
    let fresh = stacked(&stacks, 2, n);
    for p in 0..2 {
        for slot in 0..3 {
            assert_eq!(
                &fresh[p * n + slot * f..p * n + (slot + 1) * f],
                &observe(&m, p)[..]
            );
        }
    }
}

#[test]
fn frame_stacks_start_afresh_when_the_observation_layout_changes() {
    use soccer_core::observation::{FrameStacks, observation_len};
    let cfg = config(1);
    let mut m = Match::new(&cfg);
    let mut stacks = FrameStacks::new(&m);
    let mut fewer = cfg.clone();
    fewer.sensors.rays = 8;
    m.set_config(fewer.clone()).unwrap();
    stacks.push(&m);
    let n = observation_len(&fewer);
    let got = stacked(&stacks, 2, n);
    let f = frame_len(&fewer);
    for slot in 0..fewer.sensors.frame_stack as usize {
        assert_eq!(&got[slot * f..(slot + 1) * f], &observe(&m, 0)[..]);
    }
}

fn sector(team_size: u32) -> Config {
    let mut cfg = config(team_size);
    cfg.sensors.ray_shape = RayShape::Sector;
    cfg
}

/// Direction of Ray `k` out of `rays`, in radians.
fn ray_angle(k: usize, rays: u32) -> f32 {
    std::f32::consts::TAU * k as f32 / rays as f32
}

#[test]
fn a_far_ball_between_two_line_rays_is_lost_but_a_sector_ray_sees_it() {
    // Ball 10 m away, halfway between Ray 0 and Ray 1.
    let half_gap = ray_angle(1, 32) / 2.0;
    let home = Vec2::new(-8.0, -2.0);
    let ball = home + Vec2::new(half_gap.cos(), half_gap.sin()) * 10.0;
    let away = Vec2::new(8.0, 6.0);
    let line = observe(&placed(&config(1), home, away, ball), 0);
    assert!((0..32).all(|k| ray(&line, k, RayKind::Ball) == 1.0));

    let cfg = sector(1);
    let obs = observe(&placed(&cfg, home, away, ball), 0);
    let max = cfg.sensors.ray_max_range;
    let seen: Vec<usize> = (0..32)
        .filter(|&k| ray(&obs, k, RayKind::Ball) < 1.0)
        .collect();
    assert_eq!(
        seen,
        vec![0, 1],
        "the Ball straddles the edge of wedges 0 and 1"
    );
    for k in seen {
        assert!(approx(
            ray(&obs, k, RayKind::Ball),
            (10.0 - 0.25) / max,
            1e-5
        ));
    }
}

#[test]
fn a_sector_ray_reports_the_ball_and_a_player_beside_it_in_one_wedge() {
    // Opponent nearer but off to one side of wedge 0: it doesn't cover the Ball.
    let cfg = sector(1);
    let max = cfg.sensors.ray_max_range;
    let m = placed(
        &cfg,
        Vec2::new(-10.0, 0.0),
        Vec2::new(-2.0, 0.6),
        Vec2::new(0.0, -0.3),
    );
    let obs = observe(&m, 0);
    assert!(approx(
        ray(&obs, 0, RayKind::Ball),
        (10.0045 - 0.25) / max,
        1e-4
    ));
    assert!(ray(&obs, 0, RayKind::Opponent) < 1.0);
}

#[test]
fn under_occlusion_a_sector_ray_hides_only_what_is_fully_covered() {
    let cfg = sector(1);
    // Opponent right in front of the Ball: it covers all of the Ball.
    let m = placed(
        &cfg,
        Vec2::new(-4.0, 0.0),
        Vec2::new(0.0, 0.0),
        Vec2::new(3.0, 0.0),
    );
    let obs = observe(&m, 0);
    assert!(ray(&obs, 0, RayKind::Opponent) < 1.0);
    for kind in [RayKind::Ball, RayKind::Wall] {
        assert_eq!(ray(&obs, 0, kind), 1.0, "{kind:?} should be hidden");
    }
    // At 4 m the opponent is 14.4° wide and covers all of wedge 0 (11.25°),
    // mouth included; wedge 1 it covers only partly, so the mouth shows there.
    assert_eq!(ray(&obs, 0, RayKind::OpponentGoal), 1.0);
    assert!(ray(&obs, 1, RayKind::OpponentGoal) < 1.0);
    assert!(ray(&obs, 1, RayKind::Opponent) < 1.0);

    let mut see_through = cfg.clone();
    see_through.sensors.occlusion = false;
    let obs = observe(
        &placed(
            &see_through,
            m.players[0].body.pos,
            m.players[1].body.pos,
            m.ball.pos,
        ),
        0,
    );
    assert!(ray(&obs, 0, RayKind::Ball) < 1.0);
}

#[test]
fn a_sector_ray_sees_a_goal_mouth_its_centre_line_misses() {
    // From a corner, the opponent Goal mouth (5 m wide, 22 m away) falls
    // between centre lines but always overlaps some wedge.
    let cfg = sector(1);
    let hw = cfg.physics.pitch_width / 2.0;
    let max = cfg.sensors.ray_max_range;
    let home = Vec2::new(-10.0, -7.0);
    let m = placed(&cfg, home, Vec2::new(-10.0, 7.0), Vec2::new(-11.0, 0.0));
    let obs = observe(&m, 0);
    let seen: Vec<usize> = (0..32)
        .filter(|&k| ray(&obs, k, RayKind::OpponentGoal) < 1.0)
        .collect();
    assert!(!seen.is_empty());
    // The nearest point of the mouth is its lower post.
    let post = (Vec2::new(hw, -2.5) - home).length();
    let nearest = seen
        .iter()
        .map(|&k| ray(&obs, k, RayKind::OpponentGoal))
        .fold(1.0, f32::min);
    assert!(
        approx(nearest, post / max, 1e-4),
        "{nearest} vs {}",
        post / max
    );
    // Every other unobstructed direction reports a Wall along its centre line.
    for k in 0..32 {
        let blocked = [RayKind::Ball, RayKind::Opponent, RayKind::OwnGoal]
            .iter()
            .any(|&kind| ray(&obs, k, kind) < 1.0);
        if !seen.contains(&k) && !blocked {
            assert!(ray(&obs, k, RayKind::Wall) < 1.0, "ray {k}");
        }
    }
}

#[test]
fn sector_rays_keep_the_observation_length() {
    assert_eq!(frame_len(&sector(1)), frame_len(&config(1)));
    assert_eq!(frame_len(&sector(1)), 32 * RAY_KINDS + BODY_SENSE_LEN);
}

#[test]
fn sector_rays_need_at_least_four_rays() {
    let err = Config::from_toml_str(
        "[sensors]
ray_shape = \"sector\"
rays = 2
",
    )
    .unwrap_err();
    assert!(err.contains("rays >= 4"), "{err}");
    let ok = Config::from_toml_str(
        "[sensors]
ray_shape = \"sector\"
",
    )
    .unwrap();
    assert_eq!(ok.sensors.ray_shape, RayShape::Sector);
    assert_eq!(Config::preset(1).sensors.ray_shape, RayShape::Line);
}
