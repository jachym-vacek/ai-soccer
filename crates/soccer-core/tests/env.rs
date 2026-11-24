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
        let done = env.step(&[act(Movement::E, false); 2], &mut o.obs, &mut o.rew);
        assert_eq!(done, i == 14, "step {i}");
    }
    assert_eq!(env.state().ticks, 0);
    assert_eq!(env.state().ball.pos, Vec2::ZERO);
    // The returned Observation is the new Match's first one.
    let mut fresh = out(&cfg);
    Env::new(&cfg).reset(&mut fresh.obs);
    assert_eq!(o.obs, fresh.obs);
}

#[test]
fn the_score_a_match_ended_with_stays_readable_after_the_restart() {
    let mut cfg = config(1);
    cfg.rules.match_seconds = 1.0; // 15 Decision Steps
    let mut env = Env::new(&cfg);
    let mut o = out(&cfg);
    assert_eq!(env.previous_score(), [0, 0]);
    for _ in 0..14 {
        env.step(&[Action::IDLE; 2], &mut o.obs, &mut o.rew);
    }
    env.state_mut().score = [2, 1];
    assert!(env.step(&[Action::IDLE; 2], &mut o.obs, &mut o.rew));
    assert_eq!(env.state().score, [0, 0], "the new Match starts at 0-0");
    assert_eq!(env.previous_score(), [2, 1]);
}
