//! Sliders edit a copy of the config that only the Viewer's Match uses.

use soccer_core::{Config, Team};
use viewer::{AgentChoice, Session};

#[test]
fn physics_change_applies_to_the_running_match_without_restarting_it() {
    let mut s = Session::new(Config::preset(1), 0);
    s.set_agent(Team::Away, AgentChoice::ScriptedBot).unwrap();
    s.advance(1.0);
    let ticks = s.state().ticks;

    let mut c = s.config().clone();
    c.physics.player_max_speed = 1.0;
    s.apply_config(c).unwrap();
    assert_eq!(s.state().ticks, ticks);

    for _ in 0..120 {
        s.step_tick();
        for p in &s.state().players {
            assert!(p.body.vel.length() <= 1.0 + 1e-4);
        }
    }
}

#[test]
fn changing_the_ray_count_keeps_the_match_going() {
    let mut s = Session::new(Config::preset(1), 0);
    s.advance(2.0);
    let (ticks, ball) = (s.state().ticks, s.state().ball);
    let mut c = s.config().clone();
    c.sensors.rays = 8;
    s.apply_config(c).unwrap();
    assert_eq!(s.state().ticks, ticks);
    assert_eq!(s.state().ball, ball);
    assert_eq!(s.state().config().sensors.rays, 8);
}

#[test]
fn changing_team_size_starts_a_new_match_keeping_the_agents() {
    let mut s = Session::new(Config::preset(1), 0);
    s.set_agent(Team::Home, AgentChoice::Random).unwrap();
    s.set_human(Some(Team::Home));
    s.advance(2.0);
    let mut c = s.config().clone();
    c.rules.team_size = 2;
    s.apply_config(c).unwrap();
    assert_eq!(s.state().players.len(), 4);
    assert_eq!(s.state().ticks, 0);
    assert_eq!(s.actions().len(), 4);
    assert_eq!(s.agent(Team::Home), &AgentChoice::Random);
    assert_eq!(s.human_player(), Some(0));
    s.advance(1.0);
}

#[test]
fn reset_restores_the_config_the_viewer_started_with() {
    let base = Config::preset(1);
    let mut s = Session::new(base.clone(), 0);
    let mut c = s.config().clone();
    c.physics.kick_impulse = 9.0;
    c.sensors.occlusion = false;
    s.apply_config(c).unwrap();
    s.reset_config();
    assert_eq!(s.config(), &base);
}

#[test]
fn team_size_slider_moves_the_match_to_that_team_sizes_preset_pitch_and_kickoff() {
    let mut s = Session::new(Config::preset(1), 0);
    let mut c = s.config().clone();
    c.physics.kick_impulse = 9.0;
    s.apply_config(c).unwrap();

    s.set_team_size(3).unwrap();
    let p = &s.config().physics;
    assert_eq!(
        (p.pitch_width, p.pitch_height, p.goal_width),
        (40.0, 26.0, 7.0)
    );
    assert_eq!(p.kick_impulse, 9.0, "other settings are kept");
    let r = &s.config().rules;
    assert_eq!((r.kickoff_distance, r.kickoff_spread_degrees), (6.0, 120.0));
    assert_eq!(s.state().players.len(), 6);

    s.set_team_size(1).unwrap();
    let p = &s.config().physics;
    assert_eq!(
        (p.pitch_width, p.pitch_height, p.goal_width),
        (24.0, 16.0, 5.0)
    );
}

#[test]
fn an_invalid_config_is_refused_and_the_match_keeps_its_settings() {
    let mut s = Session::new(Config::preset(1), 0);
    s.advance(1.0);
    let (before, ticks) = (s.config().clone(), s.state().ticks);
    let mut c = before.clone();
    c.rules.decision_interval_ticks = 0;
    assert!(s.apply_config(c).is_err());
    assert_eq!(s.config(), &before);
    assert_eq!(s.state().ticks, ticks);
    s.advance(1.0);
}
