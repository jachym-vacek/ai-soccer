//! Changing a running Match's config: what continues, what restarts.

mod common;
use common::*;
use soccer_core::{Config, ConfigChange, Match, RayShape};

/// Two identical Matches, idle for `ticks` Ticks.
fn twins(cfg: &Config, ticks: usize) -> (Match, Match) {
    let (mut a, mut b) = (Match::with_seed(cfg, 7), Match::with_seed(cfg, 7));
    run_idle(&mut a, ticks);
    run_idle(&mut b, ticks);
    (a, b)
}

#[test]
fn a_ray_count_change_keeps_the_state_the_stalemate_timer_and_the_jitter_stream() {
    let cfg = Config::preset(1); // with Kickoff jitter
    let (mut changed, mut same) = twins(&cfg, 300); // halfway to a Stalemate Reset
    let mut fewer = cfg.clone();
    fewer.sensors.rays = 8;
    assert_eq!(changed.set_config(fewer), Ok(ConfigChange::Continued));
    assert_eq!(changed.config().sensors.rays, 8);
    assert_eq!(changed.ticks, same.ticks);
    assert_eq!(changed.ball, same.ball);

    // Both reach the Stalemate Reset on the same Tick and land on the same
    // jittered Kickoff.
    let (ea, eb) = (run_idle(&mut changed, 400), run_idle(&mut same, 400));
    assert!(
        ea.iter().any(|e| e.stalemate_reset),
        "a Stalemate Reset happened"
    );
    assert_eq!(ea, eb);
    assert_eq!(changed.ball, same.ball);
    let positions = |m: &Match| m.players.iter().map(|p| p.body.pos).collect::<Vec<_>>();
    assert_eq!(positions(&changed), positions(&same));
}

#[test]
fn a_ray_count_change_gives_observations_with_the_new_ray_count() {
    let cfg = config(1);
    let mut m = Match::new(&cfg);
    let mut more = cfg.clone();
    more.sensors.rays = 64;
    m.set_config(more.clone()).unwrap();
    let mut got = vec![0.0; soccer_core::observation::frame_len(&more)];
    m.observe(0, &mut got);
    let mut want = vec![0.0; got.len()];
    Match::new(&more).observe(0, &mut want);
    assert_eq!(got, want);
}

#[test]
fn a_team_size_change_restarts_the_match_continuing_the_random_stream() {
    let cfg = Config::preset(1);
    let mut m = Match::with_seed(&cfg, 7);
    run_idle(&mut m, 30);
    m.score = [2, 1];
    let two = cfg.with_team_size(2);
    assert_eq!(m.set_config(two.clone()), Ok(ConfigChange::Restarted));
    assert_eq!(m.players.len(), 4);
    assert_eq!((m.ticks, m.score), (0, [0, 0]));
    let fresh = Match::with_seed(&two, 7);
    assert_ne!(
        m.ball.pos, fresh.ball.pos,
        "the jitter continues, not restarts"
    );
}

#[test]
fn an_invalid_config_is_rejected_and_leaves_the_match_untouched() {
    let cfg = config(1);
    let mut m = Match::new(&cfg);
    run_idle(&mut m, 10);
    let mut bad = cfg.clone();
    bad.sensors.ray_shape = RayShape::Sector;
    bad.sensors.rays = 2;
    assert!(m.set_config(bad).is_err());
    assert_eq!(m.config(), &cfg);
    assert_eq!(m.ticks, 10);

    let mut zero = cfg.clone();
    zero.rules.decision_interval_ticks = 0;
    assert!(m.set_config(zero).is_err());
}

#[test]
fn with_team_size_moves_to_that_sizes_pitch_and_kickoff_and_keeps_the_rest() {
    for from in 1..=4 {
        for to in 1..=4 {
            assert_eq!(
                Config::preset(from).with_team_size(to),
                Config::preset(to),
                "{from} -> {to}"
            );
        }
    }
    let mut c = Config::preset(1);
    c.physics.kick_impulse = 9.0;
    c.sensors.rays = 16;
    let three = c.with_team_size(3);
    assert_eq!((three.physics.kick_impulse, three.sensors.rays), (9.0, 16));
    assert_eq!(three.rules.team_size, 3);
}

#[test]
fn team_size_is_limited_to_what_a_match_can_hold() {
    assert!(Config::from_toml_str("[rules]\nteam_size = 32\n").is_ok());
    let err = Config::from_toml_str("[rules]\nteam_size = 33\n").unwrap_err();
    assert!(err.contains("team_size"), "{err}");
    assert!(Config::from_toml_str("[rules]\nteam_size = 0\n").is_err());
    let mut c = Config::preset(1);
    c.rules.team_size = 40;
    assert!(c.validate().is_err());
}
