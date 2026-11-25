mod common;
use common::*;
use soccer_core::observation::{frame_len, observation_len};
use soccer_core::{Action, Config, Env, Movement, Vec2};

struct Out {
    obs: Vec<f32>,
    rew: Vec<f32>,
}

fn out(cfg: &Config) -> Out {
    let p = cfg.players_per_match();
    Out {
        obs: vec![f32::NAN; p * observation_len(cfg)],
        rew: vec![f32::NAN; p],
    }
}

fn no_shaping(mut cfg: Config) -> Config {
    cfg.rewards.ball_proximity = 0.0;
    cfg.rewards.ball_progress = 0.0;
    cfg.rewards.kick = 0.0;
    cfg
}

#[test]
fn a_step_advances_one_decision_step_of_ticks() {
    let cfg = config(1);
    let mut env = Env::new(&cfg);
    let mut o = out(&cfg);
    env.step(&[Action::IDLE; 2], &mut o.obs, &mut o.rew);
    assert_eq!(env.state().ticks, cfg.rules.decision_interval_ticks);
}

#[test]
fn actions_are_in_the_mirrored_frame_so_forward_is_toward_the_opponent_goal() {
    let cfg = config(1);
    let mut env = Env::new(&cfg);
    let mut o = out(&cfg);
    let fwd = act(Movement::E, false);
    env.step(&[fwd, fwd], &mut o.obs, &mut o.rew);
    let p = &env.state().players;
    assert!(p[0].body.vel.x > 0.0, "Home moves right");
    assert!(p[1].body.vel.x < 0.0, "Away moves left");
}

#[test]
fn observation_stacks_the_last_frames_oldest_first() {
    let cfg = config(1);
    let (f, k) = (frame_len(&cfg), cfg.sensors.frame_stack as usize);
    let mut env = Env::new(&cfg);
    let mut o = out(&cfg);
    env.reset(&mut o.obs);
    let mut first = vec![0.0; f];
    env.state().observe(0, &mut first);
    for i in 0..k {
        assert_eq!(
            &o.obs[i * f..(i + 1) * f],
            &first[..],
            "reset repeats the first frame"
        );
    }
    let mut history = vec![first];
    for _ in 0..4 {
        env.step(&[act(Movement::NE, false); 2], &mut o.obs, &mut o.rew);
        let mut frame = vec![0.0; f];
        env.state().observe(0, &mut frame);
        history.push(frame);
        let newest: Vec<f32> = history
            .iter()
            .rev()
            .take(k)
            .rev()
            .flatten()
            .copied()
            .collect();
        let want: Vec<f32> = if history.len() >= k {
            newest
        } else {
            let pad = k - history.len();
            std::iter::repeat_n(&history[0], pad)
                .chain(&history)
                .flatten()
                .copied()
                .collect()
        };
        assert_eq!(&o.obs[..k * f], &want[..]);
    }
}

#[test]
fn goal_reward_is_shared_plus_for_the_scoring_team_minus_for_the_conceding_team() {
    let cfg = no_shaping(config(2));
    let mut env = Env::new(&cfg);
    let mut o = out(&cfg);
    let hw = cfg.physics.pitch_width / 2.0;
    let m = env.state_mut();
    m.ball.pos = Vec2::new(hw - 0.5, 0.0);
    m.ball.vel = Vec2::new(15.0, 0.0);
    env.step(&[Action::IDLE; 4], &mut o.obs, &mut o.rew);
    assert_eq!(o.rew, vec![1.0, 1.0, -1.0, -1.0]);
    assert_eq!(env.state().score, [1, 0]);
}

#[test]
fn kick_shaping_rewards_only_the_kicker() {
    let mut cfg = no_shaping(config(1));
    cfg.rewards.kick = 0.25;
    let mut env = Env::new(&cfg);
    let mut o = out(&cfg);
    let m = env.state_mut();
    m.players[0].body.pos = Vec2::new(-0.9, 0.0);
    let kick = act(Movement::Stand, true);
    env.step(&[kick, kick], &mut o.obs, &mut o.rew);
    assert_eq!(o.rew, vec![0.25, 0.0]);
}

#[test]
fn proximity_shaping_rewards_approaching_the_ball() {
    let mut cfg = no_shaping(config(1));
    cfg.rewards.ball_proximity = 1.0;
    let mut env = Env::new(&cfg);
    let mut o = out(&cfg);
    // Home runs at the Ball, Away runs away from it.
    env.step(
        &[act(Movement::E, false), act(Movement::W, false)],
        &mut o.obs,
        &mut o.rew,
    );
    assert!(o.rew[0] > 0.0);
    assert!(o.rew[1] < 0.0);
}

#[test]
fn progress_shaping_rewards_ball_moving_toward_the_opponent_goal() {
    let mut cfg = no_shaping(config(1));
    cfg.rewards.ball_progress = 1.0;
    let mut env = Env::new(&cfg);
    let mut o = out(&cfg);
    env.state_mut().ball.vel = Vec2::new(5.0, 0.0);
    env.step(&[Action::IDLE; 2], &mut o.obs, &mut o.rew);
    assert!(o.rew[0] > 0.0);
    assert!(approx(o.rew[1], -o.rew[0], 1e-6));
}

#[test]
fn shaping_scale_zero_leaves_only_the_goal_reward() {
    let cfg = config(1);
    let mut env = Env::new(&cfg);
    env.set_shaping_scale(0.0);
    let mut o = out(&cfg);
    env.state_mut().ball.vel = Vec2::new(5.0, 0.0);
    env.step(&[act(Movement::E, false); 2], &mut o.obs, &mut o.rew);
    assert_eq!(o.rew, vec![0.0, 0.0]);
}

#[test]
fn match_end_sets_done_and_starts_a_new_match_at_kickoff() {
    let mut cfg = config(1);
    cfg.rules.match_seconds = 1.0; // 60 Ticks = 15 Decision Steps
    let mut env = Env::new(&cfg);
    let mut o = out(&cfg);
    for i in 0..15 {
        let done = env
            .step(&[act(Movement::E, false); 2], &mut o.obs, &mut o.rew)
            .done;
        assert_eq!(done, i == 14, "step {i}");
    }
    assert_eq!(env.state().ticks, 0);
    assert_eq!(env.state().ball.pos, Vec2::ZERO);
    // The returned Observation is the new Match's first one.
    let mut fresh = out(&cfg);
    Env::new(&cfg).reset(&mut fresh.obs);
    assert_eq!(o.obs, fresh.obs);
}

/// A 1v1 Match whose Decision Steps last 10 s, long enough for several Goals.
fn long_steps() -> Config {
    let mut cfg = config(1);
    cfg.rules.match_seconds = 120.0;
    cfg.rules.decision_interval_ticks = 600;
    cfg
}

#[test]
fn a_step_reports_the_goals_each_team_scored_during_it() {
    let cfg = no_shaping(config(2));
    let mut env = Env::new(&cfg);
    let mut o = out(&cfg);
    let quiet = env.step(&[Action::IDLE; 4], &mut o.obs, &mut o.rew);
    assert_eq!(quiet.goals, [0, 0]);
    let hw = cfg.physics.pitch_width / 2.0;
    let m = env.state_mut();
    m.ball.pos = Vec2::new(hw - 0.5, 0.0);
    m.ball.vel = Vec2::new(15.0, 0.0);
    let scored = env.step(&[Action::IDLE; 4], &mut o.obs, &mut o.rew);
    assert_eq!(scored.goals, [1, 0]);
    assert!(!scored.done);
}

#[test]
fn a_team_scoring_twice_in_one_decision_step_counts_both_goals() {
    let cfg = long_steps();
    let mut env = Env::new(&cfg);
    let mut o = out(&cfg);
    // Home dribbles at the Away Goal; Away steps out of the way.
    let s = env.step(
        &[act(Movement::E, true), act(Movement::N, false)],
        &mut o.obs,
        &mut o.rew,
    );
    assert!(s.goals[0] >= 2, "{:?}", s.goals);
    assert_eq!(s.goals, env.state().score);
}

#[test]
fn both_teams_scoring_in_one_decision_step_counts_each_teams_goals() {
    let cfg = long_steps();
    let mut env = Env::new(&cfg);
    let mut o = out(&cfg);
    let hw = cfg.physics.pitch_width / 2.0;
    let m = env.state_mut();
    m.ball.pos = Vec2::new(hw - 0.5, 0.0);
    m.ball.vel = Vec2::new(15.0, 0.0);
    // Home scores on the first Tick, then Away dribbles at the Home Goal.
    let s = env.step(
        &[act(Movement::N, false), act(Movement::E, true)],
        &mut o.obs,
        &mut o.rew,
    );
    assert_eq!(s.goals[0], 1);
    assert!(s.goals[1] >= 1, "{:?}", s.goals);
    assert_eq!(s.goals, env.state().score);
}

#[test]
fn goals_on_the_match_ending_decision_step_are_reported_after_the_restart() {
    let mut cfg = long_steps();
    cfg.rules.match_seconds = 10.0; // one Decision Step
    let mut env = Env::new(&cfg);
    let mut o = out(&cfg);
    let s = env.step(
        &[act(Movement::E, true), act(Movement::N, false)],
        &mut o.obs,
        &mut o.rew,
    );
    assert!(s.done);
    assert_eq!(env.state().score, [0, 0], "the new Match starts at 0-0");
    assert!(s.goals[0] >= 1, "{:?}", s.goals);
}

#[test]
fn a_match_lasts_decision_steps_per_match_even_when_the_interval_does_not_divide_it() {
    let mut cfg = config(1);
    cfg.rules.match_seconds = 1.0; // 60 Ticks
    cfg.rules.decision_interval_ticks = 7; // the last Decision Step is cut short
    assert_eq!(cfg.decision_steps_per_match(), 9);
    let mut env = Env::new(&cfg);
    let mut o = out(&cfg);
    let steps = (1..)
        .find(|_| env.step(&[Action::IDLE; 2], &mut o.obs, &mut o.rew).done)
        .unwrap();
    assert_eq!(steps, cfg.decision_steps_per_match());
}
