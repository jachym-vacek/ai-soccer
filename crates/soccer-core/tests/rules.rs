mod common;
use common::*;
use soccer_core::{Match, Team, Vec2};

#[test]
fn kickoff_puts_ball_at_centre_and_players_symmetric_and_equidistant() {
    for team_size in [1, 2, 3] {
        let cfg = config(team_size);
        let m = Match::new(&cfg);
        assert_eq!(m.ball.pos, Vec2::ZERO);
        assert_eq!(m.ball.vel, Vec2::ZERO);
        assert_eq!(m.score, [0, 0]);
        assert_eq!(m.players.len(), 2 * team_size as usize);
        let n = team_size as usize;
        for i in 0..n {
            let home = &m.players[i];
            let away = &m.players[n + i];
            assert_eq!(home.team, Team::Home);
            assert_eq!(away.team, Team::Away);
            assert!(home.body.pos.x < 0.0, "Home starts on the left");
            // Away Player i is the mirror image of Home Player i.
            assert!(approx(away.body.pos.x, -home.body.pos.x, 1e-6));
            assert!(approx(away.body.pos.y, home.body.pos.y, 1e-6));
            for p in [home, away] {
                assert!(approx(
                    p.body.pos.length(),
                    cfg.rules.kickoff_distance,
                    1e-4
                ));
                assert_eq!(p.body.vel, Vec2::ZERO);
                assert_eq!(p.kick_cooldown, 0);
            }
        }
    }
}

fn ball_rolling_at_goal(m: &mut Match, sign: f32, y: f32) {
    let hw = m.config().physics.pitch_width / 2.0;
    // Players out of the way, near the side wall.
    m.players[0].body.pos = Vec2::new(-2.0, -7.0);
    m.players[1].body.pos = Vec2::new(2.0, -7.0);
    m.ball.pos = Vec2::new(sign * (hw - 2.0), y);
    m.ball.vel = Vec2::new(sign * 12.0, 0.0);
}

#[test]
fn ball_fully_crossing_the_right_goal_line_scores_for_home_then_kickoff() {
    let mut m = Match::new(&config(1));
    ball_rolling_at_goal(&mut m, 1.0, 0.0);
    let (hw, r) = (
        m.config().physics.pitch_width / 2.0,
        m.config().physics.ball_radius,
    );
    let mut scored = false;
    for _ in 0..60 {
        let x_before = m.ball.pos.x;
        let ev = m.tick(&idle(&m));
        if let Some(team) = ev.goal {
            assert_eq!(team, Team::Home);
            assert!(x_before - r <= hw, "not scored before fully crossing");
            scored = true;
            break;
        }
        assert!(m.ball.pos.x - r <= hw, "fully across but no Goal");
    }
    assert!(scored);
    assert_eq!(m.score, [1, 0]);
    assert_eq!(m.ball.pos, Vec2::ZERO, "Kickoff after a Goal");
    assert!(approx(
        m.players[0].body.pos.length(),
        m.config().rules.kickoff_distance,
        1e-4
    ));
}

#[test]
fn ball_into_the_left_goal_scores_for_away() {
    let mut m = Match::new(&config(1));
    ball_rolling_at_goal(&mut m, -1.0, 1.0);
    let goals: Vec<_> = run_idle(&mut m, 60)
        .into_iter()
        .filter_map(|e| e.goal)
        .collect();
    assert_eq!(goals, vec![Team::Away]);
    assert_eq!(m.score, [0, 1]);
}

#[test]
fn ball_hitting_the_post_does_not_score() {
    let mut m = Match::new(&config(1));
    let gh = m.config().physics.goal_width / 2.0;
    ball_rolling_at_goal(&mut m, 1.0, gh + 0.1);
    let evs = run_idle(&mut m, 30);
    assert!(evs.iter().all(|e| e.goal.is_none()));
    assert!(m.ball.vel.x < 0.0, "bounced back off the post");
}

#[test]
fn match_ends_when_the_timer_runs_out() {
    let mut cfg = config(1);
    cfg.rules.match_seconds = 2.0;
    let mut m = Match::new(&cfg);
    let evs = run_idle(&mut m, 120);
    assert!(evs[..119].iter().all(|e| !e.match_over));
    assert!(evs[119].match_over);
    assert!(m.is_over());
}

#[test]
fn stalemate_reset_when_ball_barely_moves_for_the_configured_time() {
    let mut cfg = config(1);
    cfg.rules.stalemate_seconds = 1.0;
    let mut m = Match::new(&cfg);
    m.ball.pos = Vec2::new(3.0, 3.0);
    m.players[0].body.pos = Vec2::new(-5.0, 0.0);
    // The first Tick notices the Ball moved (we placed it) and restarts the timer.
    let evs = run_idle(&mut m, 61);
    assert!(evs[..60].iter().all(|e| !e.stalemate_reset));
    assert!(evs[60].stalemate_reset);
    assert_eq!(m.ball.pos, Vec2::ZERO);
    assert_eq!(m.players[0].body.pos, Match::new(&cfg).players[0].body.pos);
}

#[test]
fn moving_ball_postpones_the_stalemate_reset() {
    let mut cfg = config(1);
    cfg.rules.stalemate_seconds = 1.0;
    let mut m = Match::new(&cfg);
    // Move the Ball more than `stalemate_distance` every half second.
    for t in 0..180 {
        if t % 30 == 0 {
            m.ball.pos.x += 1.5 * cfg.rules.stalemate_distance;
            if m.ball.pos.x > 8.0 {
                m.ball.pos.x = -8.0;
            }
        }
        let ev = m.tick(&idle(&m));
        assert!(!ev.stalemate_reset, "reset at tick {t}");
    }
}

#[test]
fn nobody_has_possession_at_kickoff() {
    let cfg = config(1);
    let m = Match::new(&cfg);
    for i in 0..m.players.len() {
        assert!(!m.ball_in_kick_reach(i));
    }
}

#[test]
fn kickoff_jitter_nudges_every_body_within_its_radius_and_breaks_the_mirror() {
    let mut cfg = config(2);
    cfg.rules.kickoff_jitter = 0.5;
    let reference = Match::new(&config(2));
    let m = Match::with_seed(&cfg, 7);
    assert!(m.ball.pos.length() <= 0.5 + 1e-6);
    assert_ne!(m.ball.pos, Vec2::ZERO);
    for (p, r) in m.players.iter().zip(&reference.players) {
        assert!((p.body.pos - r.body.pos).length() <= 0.5 + 1e-6);
    }
    let n = 2;
    assert!(
        (0..n).any(|i| m.players[n + i].body.pos != m.players[i].body.pos.mirror_x()),
        "Away is no longer an exact mirror of Home"
    );
}

#[test]
fn kickoff_jitter_is_redrawn_after_a_goal_or_stalemate_and_is_seeded() {
    let mut cfg = config(1);
    cfg.rules.kickoff_jitter = 0.5;
    let first = Match::with_seed(&cfg, 3).ball.pos;
    assert_eq!(
        Match::with_seed(&cfg, 3).ball.pos,
        first,
        "same seed, same jitter"
    );
    assert_ne!(Match::with_seed(&cfg, 4).ball.pos, first);

    let mut m = Match::with_seed(&cfg, 3);
    let ticks = cfg.stalemate_ticks() as usize;
    let events = run_idle(&mut m, ticks);
    assert!(events.iter().any(|e| e.stalemate_reset));
    assert_ne!(m.ball.pos, first, "a Stalemate Reset draws a fresh jitter");

    let mut m = Match::with_seed(&cfg, 3);
    m.restart();
    assert_ne!(
        m.ball.pos, first,
        "a restarted Match continues the random stream"
    );
}

#[test]
fn larger_teams_start_farther_out_on_a_wider_arc_from_their_preset() {
    // Worked by hand: Home Players on an arc around the Ball, centred on −x.
    let cases: [(u32, &[(f32, f32)]); 3] = [
        (1, &[(-4.0, 0.0)]),
        // 5 m out, 90° arc: ±45°.
        (2, &[(-3.5355, -3.5355), (-3.5355, 3.5355)]),
        // 6 m out, 120° arc: −60°, 0°, +60°.
        (3, &[(-3.0, -5.1962), (-6.0, 0.0), (-3.0, 5.1962)]),
    ];
    for (team_size, expected) in cases {
        let mut cfg = soccer_core::Config::preset(team_size);
        cfg.rules.kickoff_jitter = 0.0;
        let m = Match::new(&cfg);
        for (p, &(x, y)) in m.players.iter().zip(expected) {
            assert!(
                approx(p.body.pos.x, x, 1e-3) && approx(p.body.pos.y, y, 1e-3),
                "{team_size}v{team_size}: {:?} vs ({x}, {y})",
                p.body.pos
            );
        }
    }
}

#[test]
fn kickoff_formation_can_be_overridden_in_the_config() {
    let cfg = soccer_core::Config::from_toml_str(
        "[rules]\nteam_size = 2\nkickoff_distance = 3.0\nkickoff_spread_degrees = 180.0\nkickoff_jitter = 0.0\n",
    )
    .unwrap();
    let m = Match::new(&cfg);
    assert!(approx(m.players[0].body.pos.x, 0.0, 1e-4));
    assert!(approx(m.players[0].body.pos.y, -3.0, 1e-4));
    assert!(approx(m.players[1].body.pos.y, 3.0, 1e-4));
}
