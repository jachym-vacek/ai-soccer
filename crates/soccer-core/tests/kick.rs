mod common;
use common::*;
use soccer_core::{Action, Match, Movement, Vec2};

/// Home Player at the origin, Ball placed `gap` metres (edge to edge) away in `dir`.
fn setup(gap: f32, dir: Vec2) -> Match {
    let mut m = Match::new(&config(1));
    m.players[1].body.pos = Vec2::new(10.0, 7.0);
    let ph = &m.config().physics;
    let c = ph.player_radius + ph.ball_radius + gap;
    m.players[0].body.pos = Vec2::ZERO;
    m.ball.pos = dir.normalized() * c;
    m
}

const KICK: Action = Action {
    movement: Movement::Stand,
    kick: true,
};

#[test]
fn kick_within_reach_launches_ball_from_player_centre_through_ball_centre() {
    let dir = Vec2::new(1.0, 2.0).normalized();
    let mut m = setup(0.1, dir);
    let ev = m.tick(&[KICK, Action::IDLE]);
    assert!(ev.kicked(0));
    let ph = &m.config().physics;
    let speed = m.ball.vel.length();
    let expected = ph.kick_impulse / ph.ball_mass;
    // One Tick of damping applies after the Kick.
    assert!(
        speed > 0.9 * expected && speed <= expected + 1e-3,
        "speed {speed} vs {expected}"
    );
    assert!(m.ball.vel.normalized().dot(dir) > 0.9999);
}

#[test]
fn kick_out_of_reach_does_nothing() {
    let mut m = setup(0.5, Vec2::new(1.0, 0.0));
    assert!(m.config().physics.kick_reach < 0.5);
    let ev = m.tick(&[KICK, Action::IDLE]);
    assert!(!ev.kicked(0));
    assert_eq!(m.ball.vel, Vec2::ZERO);
    assert_eq!(m.players[0].kick_cooldown, 0);
}

#[test]
fn kick_has_a_cooldown_before_the_next_kick_works() {
    let mut m = setup(0.1, Vec2::new(1.0, 0.0));
    let cooldown = m.config().kick_cooldown_ticks();
    assert_eq!(cooldown, 15, "0.25 s at 60 Ticks/s");
    assert!(m.tick(&[KICK, Action::IDLE]).kicked(0));
    let mut ticks_until_next = None;
    for t in 1..=cooldown + 1 {
        // Keep the Ball in reach so only the cooldown can block the Kick.
        let p = m.players[0].body.pos;
        m.ball.pos = p + Vec2::new(0.85, 0.0);
        m.ball.vel = Vec2::ZERO;
        if m.tick(&[KICK, Action::IDLE]).kicked(0) {
            ticks_until_next = Some(t);
            break;
        }
    }
    assert_eq!(ticks_until_next, Some(cooldown));
}

#[test]
fn ball_within_kick_reach_is_measured_from_the_players_edge() {
    let m = setup(0.29, Vec2::new(0.0, 1.0));
    assert!(m.ball_in_kick_reach(0));
    let m = setup(0.31, Vec2::new(0.0, 1.0));
    assert!(!m.ball_in_kick_reach(0));
}
