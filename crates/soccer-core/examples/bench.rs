//! Simulation throughput benchmark (Rust only, no Python overhead).
//!
//! `cargo run --release -p soccer-core --example bench -- [n_matches] [seconds] [team_size] [line|sector]`
//!
//! Steps a BatchEnv with Random Agents, including Observations, rewards and
//! frame stacking on every Decision Step, and reports aggregate Ticks/s.

use soccer_core::{Action, BatchEnv, Config, RayShape};
use std::time::{Duration, Instant};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let n: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(1024);
    let secs: f64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(5.0);
    let team_size: u32 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1);
    let mut cfg = Config::preset(team_size);
    if args.get(4).map(String::as_str) == Some("sector") {
        cfg.sensors.ray_shape = RayShape::Sector;
    }
    let mut b = BatchEnv::new(&cfg, n, 0);
    let p = b.players_per_match();
    let mut obs = vec![0.0; n * p * b.observation_len()];
    let mut rew = vec![0.0; n * p];
    let mut done = vec![false; n];
    let mut goals = vec![0; 2 * n];
    let mut actions = vec![Action::IDLE; n * p];
    b.reset(&mut obs);
    // Warm up.
    for _ in 0..20 {
        b.random_actions(&mut actions);
        b.step(&actions, &mut obs, &mut rew, &mut done, &mut goals);
    }
    let start = Instant::now();
    let mut steps = 0u64;
    while start.elapsed() < Duration::from_secs_f64(secs) {
        b.random_actions(&mut actions);
        b.step(&actions, &mut obs, &mut rew, &mut done, &mut goals);
        steps += 1;
    }
    let el = start.elapsed().as_secs_f64();
    let ticks = steps * n as u64 * cfg.rules.decision_interval_ticks as u64;
    println!(
        "{team_size}v{team_size}, {n} Matches, {} threads: {:.0} Ticks/s, {:.0} Decision Steps/s per Player",
        rayon::current_num_threads(),
        ticks as f64 / el,
        (steps * (n * p) as u64) as f64 / el
    );
}
