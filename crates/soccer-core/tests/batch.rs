mod common;
use common::*;
use soccer_core::agents::{Rng, random_action};
use soccer_core::observation::observation_len;
use soccer_core::{Action, BatchEnv, Config, Env};

struct Buffers {
    obs: Vec<f32>,
    rew: Vec<f32>,
    done: Vec<bool>,
    goals: Vec<u32>,
    actions: Vec<Action>,
}

fn buffers(b: &BatchEnv) -> Buffers {
    let n = b.n_matches() * b.players_per_match();
    Buffers {
        obs: vec![0.0; n * b.observation_len()],
        rew: vec![0.0; n],
        done: vec![false; b.n_matches()],
        goals: vec![0; 2 * b.n_matches()],
        actions: vec![Action::IDLE; n],
    }
}

/// Run `steps` Decision Steps with the batch's Random Agents; returns every output.
fn trajectory(
    cfg: &Config,
    n: usize,
    seed: u64,
    steps: usize,
) -> Vec<(Vec<f32>, Vec<f32>, Vec<bool>)> {
    let mut b = BatchEnv::new(cfg, n, seed);
    let mut buf = buffers(&b);
    b.reset(&mut buf.obs);
    (0..steps)
        .map(|_| {
            b.random_actions(&mut buf.actions);
            b.step(
                &buf.actions,
                &mut buf.obs,
                &mut buf.rew,
                &mut buf.done,
                &mut buf.goals,
            );
            (buf.obs.clone(), buf.rew.clone(), buf.done.clone())
        })
        .collect()
}

#[test]
fn batch_reports_its_shapes() {
    let cfg = config(2);
    let b = BatchEnv::new(&cfg, 5, 0);
    assert_eq!(b.n_matches(), 5);
    assert_eq!(b.players_per_match(), 4);
    assert_eq!(b.observation_len(), observation_len(&cfg));
}

#[test]
fn same_seed_gives_an_identical_trajectory() {
    let mut cfg = config(1);
    cfg.rules.match_seconds = 3.0; // include Match restarts
    let a = trajectory(&cfg, 16, 42, 120);
    let b = trajectory(&cfg, 16, 42, 120);
    assert!(a == b);
    assert!(
        a.iter().any(|(_, _, d)| d.iter().any(|&x| x)),
        "a Match ended"
    );
    let c = trajectory(&cfg, 16, 43, 120);
    assert!(a != c, "a different seed gives different Random Actions");
}

#[test]
fn parallel_batch_matches_stepping_each_match_on_its_own() {
    let cfg = config(1);
    let (n, p) = (8, cfg.players_per_match());
    let mut batch = BatchEnv::new(&cfg, n, 1);
    let mut buf = buffers(&batch);
    batch.reset(&mut buf.obs);
    let mut envs: Vec<Env> = (0..n).map(|_| Env::new(&cfg)).collect();
    let ol = observation_len(&cfg);
    let mut rng = Rng::new(99);
    for _ in 0..50 {
        for a in buf.actions.iter_mut() {
            *a = random_action(&mut rng);
        }
        batch.step(
            &buf.actions,
            &mut buf.obs,
            &mut buf.rew,
            &mut buf.done,
            &mut buf.goals,
        );
        for (i, env) in envs.iter_mut().enumerate() {
            let (mut obs, mut rew) = (vec![0.0; p * ol], vec![0.0; p]);
            let s = env.step(&buf.actions[i * p..(i + 1) * p], &mut obs, &mut rew);
            assert_eq!(&buf.obs[i * p * ol..(i + 1) * p * ol], &obs[..]);
            assert_eq!(&buf.rew[i * p..(i + 1) * p], &rew[..]);
            assert_eq!(buf.done[i], s.done);
            assert_eq!(&buf.goals[2 * i..2 * i + 2], &s.goals[..]);
        }
    }
}

#[test]
fn scripted_bot_actions_are_written_for_every_player() {
    let cfg = config(1);
    let b = BatchEnv::new(&cfg, 3, 0);
    let mut buf = buffers(&b);
    b.scripted_bot_actions(&mut buf.actions);
    // At Kickoff every Player is lined up behind the Ball and runs forward.
    assert!(
        buf.actions
            .iter()
            .all(|a| a.movement == soccer_core::Movement::E)
    );
}

#[test]
fn index_actions_are_validated() {
    let cfg = config(1);
    let mut b = BatchEnv::new(&cfg, 2, 0);
    let mut buf = buffers(&b);
    let good = vec![0i64; 2 * 2 * 2];
    assert!(
        b.step_indices(
            &good,
            &mut buf.obs,
            &mut buf.rew,
            &mut buf.done,
            &mut buf.goals
        )
        .is_ok()
    );
    let mut bad = good.clone();
    bad[0] = 9;
    assert!(
        b.step_indices(
            &bad,
            &mut buf.obs,
            &mut buf.rew,
            &mut buf.done,
            &mut buf.goals
        )
        .is_err()
    );
    assert!(
        b.step_indices(
            &good[1..],
            &mut buf.obs,
            &mut buf.rew,
            &mut buf.done,
            &mut buf.goals
        )
        .is_err()
    );
}
