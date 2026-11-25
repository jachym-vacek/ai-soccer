mod common;
use common::*;
use soccer_core::{Action, Match, Movement, Vec2};

/// A 1v1 Match with the Away Player parked out of the way in a corner.
fn lone_match() -> Match {
    let mut m = Match::new(&config(1));
    let ph = &m.config().physics;
    m.players[1].body.pos = Vec2::new(ph.pitch_width / 2.0 - 1.0, ph.pitch_height / 2.0 - 1.0);
    m
}

#[test]
fn player_accelerates_in_its_movement_direction_up_to_max_speed() {
    let mut m = lone_match();
    let max = m.config().physics.player_max_speed;
    let mut prev = 0.0;
    for _ in 0..10 {
        m.tick(&[act(Movement::N, false), Action::IDLE]);
        let v = m.players[0].body.vel;
        assert!(v.y > prev && approx(v.x, 0.0, 1e-6));
        prev = v.y;
    }
    for _ in 0..300 {
        m.tick(&[act(Movement::NE, false), Action::IDLE]);
        assert!(m.players[0].body.vel.length() <= max + 1e-4);
    }
}

#[test]
fn standing_player_comes_to_rest_through_damping() {
    let mut m = lone_match();
    m.players[0].body.vel = Vec2::new(0.0, 3.0);
    run_idle(&mut m, 600);
    assert!(m.players[0].body.vel.length() < 0.01);
}

#[test]
fn rolling_ball_slows_down_and_moves_along_its_velocity() {
    let mut m = lone_match();
    m.players[0].body.pos = Vec2::new(-10.0, -6.0);
    m.ball.vel = Vec2::new(0.0, 2.0);
    run_idle(&mut m, 30);
    assert!(m.ball.vel.y > 0.0 && m.ball.vel.y < 2.0);
    assert!(m.ball.pos.y > 0.0 && approx(m.ball.pos.x, 0.0, 1e-6));
}

#[test]
fn ball_bounces_off_the_side_wall_with_restitution() {
    let mut m = lone_match();
    let ph = m.config().physics.clone();
    m.players[0].body.pos = Vec2::new(-10.0, -6.0);
    m.ball.pos = Vec2::new(0.0, ph.pitch_height / 2.0 - 1.0);
    m.ball.vel = Vec2::new(1.0, 10.0);
    let mut bounced = false;
    for _ in 0..30 {
        let before = m.ball.vel.y;
        m.tick(&[Action::IDLE, Action::IDLE]);
        assert!(m.ball.pos.y + ph.ball_radius <= ph.pitch_height / 2.0 + 1e-4);
        if before > 0.0 && m.ball.vel.y < 0.0 {
            bounced = true;
            // Restitution < 1 loses speed; bounce keeps the along-wall component going.
            assert!(-m.ball.vel.y < before * ph.wall_restitution + 1e-3);
            assert!(m.ball.vel.x > 0.0);
        }
    }
    assert!(bounced);
}

#[test]
fn ball_bounces_off_the_end_wall_beside_the_goal_mouth() {
    let mut m = lone_match();
    let ph = m.config().physics.clone();
    m.players[0].body.pos = Vec2::new(-10.0, -6.0);
    m.players[1].body.pos = Vec2::new(-10.0, 6.0);
    let y = ph.goal_width / 2.0 + 1.0; // outside the mouth
    m.ball.pos = Vec2::new(ph.pitch_width / 2.0 - 1.0, y);
    m.ball.vel = Vec2::new(10.0, 0.0);
    let evs = run_idle(&mut m, 30);
    assert!(evs.iter().all(|e| e.goal.is_none()));
    assert!(m.ball.vel.x < 0.0);
    assert!(m.ball.pos.x + ph.ball_radius <= ph.pitch_width / 2.0 + 1e-4);
}

#[test]
fn players_never_leave_the_pitch_not_even_through_a_goal_mouth() {
    let mut m = lone_match();
    let ph = m.config().physics.clone();
    m.players[0].body.pos = Vec2::new(-ph.pitch_width / 2.0 + 2.0, 0.0);
    for _ in 0..120 {
        m.tick(&[act(Movement::W, false), Action::IDLE]);
    }
    let p = m.players[0].body.pos;
    assert!(approx(p.x, -ph.pitch_width / 2.0 + ph.player_radius, 1e-4));
    for _ in 0..240 {
        m.tick(&[act(Movement::S, false), Action::IDLE]);
    }
    let p = m.players[0].body.pos;
    assert!(approx(p.y, -ph.pitch_height / 2.0 + ph.player_radius, 1e-4));
}

#[test]
fn running_into_the_ball_pushes_it_forward() {
    let mut m = lone_match();
    m.players[0].body.pos = Vec2::new(-3.0, 0.0);
    for _ in 0..60 {
        m.tick(&[act(Movement::E, false), Action::IDLE]);
        let ph = &m.config().physics;
        let gap = (m.ball.pos - m.players[0].body.pos).length();
        assert!(
            gap >= ph.player_radius + ph.ball_radius - 1e-3,
            "no overlap"
        );
    }
    assert!(m.ball.pos.x > 0.5);
    assert!(m.ball.vel.x > 0.0);
}

#[test]
fn colliding_players_do_not_overlap_and_exchange_momentum() {
    let mut m = Match::new(&config(1));
    m.ball.pos = Vec2::new(0.0, 6.0);
    m.players[0].body.pos = Vec2::new(-2.0, 0.0);
    m.players[1].body.pos = Vec2::new(2.0, 0.0);
    let r = m.config().physics.player_radius;
    for _ in 0..60 {
        m.tick(&[act(Movement::E, false), act(Movement::W, false)]);
        let d = (m.players[1].body.pos - m.players[0].body.pos).length();
        assert!(d >= 2.0 * r - 1e-3);
    }
    // Symmetric head-on push: they end up pressed together at the centre.
    let mid = (m.players[0].body.pos.x + m.players[1].body.pos.x) / 2.0;
    assert!(approx(mid, 0.0, 1e-3));
}

#[test]
fn moving_ball_bounces_off_a_standing_player() {
    let mut m = lone_match();
    m.players[0].body.pos = Vec2::new(3.0, 0.0);
    m.ball.vel = Vec2::new(8.0, 0.0);
    run_idle(&mut m, 30);
    assert!(m.ball.vel.x < 0.0, "ball rebounds");
    assert!(
        m.players[0].body.vel.x > 0.0 || m.players[0].body.pos.x > 3.0,
        "player is nudged"
    );
}
