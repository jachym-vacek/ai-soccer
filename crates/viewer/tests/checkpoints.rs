//! Checkpoints as Agents in the Viewer (docs/SPEC.md §5, Milestone 4).

mod common;
use common::*;
use soccer_core::Team;
use std::path::Path;
use viewer::{AgentChoice, Session};

const E: usize = 1;
const N: usize = 3;

fn checkpoint(run: &Path, name: &str) -> AgentChoice {
    AgentChoice::Checkpoint {
        run: run.to_path_buf(),
        name: name.into(),
    }
}

fn run_ticks(s: &mut Session, n: usize) {
    for _ in 0..n {
        s.step_tick();
    }
}

#[test]
fn checkpoints_play_their_policy_in_each_teams_mirrored_frame() {
    let root = tempfile::tempdir().unwrap();
    let dir = make_run(root.path(), "r");
    write_checkpoint(&dir, "ckpt_000020", &run_config(), E);
    let mut s = Session::new(run_config(), 0);
    s.set_agent(Team::Home, checkpoint(&dir, "ckpt_000020"))
        .unwrap();
    s.set_agent(Team::Away, checkpoint(&dir, "ckpt_000020"))
        .unwrap();
    assert_eq!(s.agent(Team::Home).label(), "ckpt_000020");
    run_ticks(&mut s, 20);
    // "East" means toward the opponent Goal for both Teams.
    let p = &s.state().players;
    assert!(
        p[0].body.vel.x > 1.0,
        "Home attacks +x: {:?}",
        p[0].body.vel
    );
    assert!(
        p[1].body.vel.x < -1.0,
        "Away attacks -x: {:?}",
        p[1].body.vel
    );
    assert!(s.actions()[0].kick, "the Checkpoint always Kicks");
    assert_eq!(s.agent_problem(Team::Home), None);
}

#[test]
fn a_missing_checkpoint_is_an_error_and_keeps_the_previous_agent() {
    let root = tempfile::tempdir().unwrap();
    let dir = make_run(root.path(), "r");
    let mut s = Session::new(run_config(), 0);
    assert!(
        s.set_agent(Team::Home, checkpoint(&dir, "ckpt_999999"))
            .is_err()
    );
    assert_eq!(s.agent(Team::Home), &AgentChoice::ScriptedBot);
}

#[test]
fn human_can_play_against_a_checkpoint() {
    let root = tempfile::tempdir().unwrap();
    let dir = make_run(root.path(), "r");
    write_checkpoint(&dir, "ckpt_000020", &run_config(), E);
    let mut s = Session::new(run_config(), 0);
    s.set_human(Some(Team::Home));
    s.set_agent(Team::Away, checkpoint(&dir, "ckpt_000020"))
        .unwrap();
    s.human.up = true;
    run_ticks(&mut s, 20);
    let p = &s.state().players;
    assert!(p[0].body.vel.y > 1.0, "Human moves up: {:?}", p[0].body.vel);
    assert!(
        p[1].body.vel.x < -1.0,
        "Checkpoint attacks: {:?}",
        p[1].body.vel
    );
}

#[test]
fn follow_latest_hot_reloads_a_newer_checkpoint() {
    let root = tempfile::tempdir().unwrap();
    let dir = make_run(root.path(), "r");
    write_checkpoint(&dir, "ckpt_000020", &run_config(), E);
    let mut s = Session::new(run_config(), 0);
    s.set_agent(Team::Home, AgentChoice::FollowLatest { run: dir.clone() })
        .unwrap();
    assert_eq!(
        s.checkpoint_in_use(Team::Home).as_deref(),
        Some("ckpt_000020")
    );
    run_ticks(&mut s, 20);
    assert!(s.state().players[0].body.vel.x > 1.0);

    // A training job writes a newer Checkpoint while the Match runs.
    write_checkpoint(&dir, "ckpt_000040", &run_config(), N);
    s.refresh_checkpoints();
    assert_eq!(
        s.checkpoint_in_use(Team::Home).as_deref(),
        Some("ckpt_000040")
    );
    run_ticks(&mut s, 30);
    let v = s.state().players[0].body.vel;
    assert!(v.y > 1.0 && v.y > v.x, "now plays the new Policy: {v:?}");
}

#[test]
fn follow_latest_waits_for_a_runs_first_checkpoint() {
    let root = tempfile::tempdir().unwrap();
    let dir = make_run(root.path(), "r");
    let mut s = Session::new(run_config(), 0);
    s.set_agent(Team::Home, AgentChoice::FollowLatest { run: dir.clone() })
        .unwrap();
    assert_eq!(s.checkpoint_in_use(Team::Home), None);
    assert!(s.agent_problem(Team::Home).is_some());
    run_ticks(&mut s, 20);
    assert_eq!(s.actions()[0], soccer_core::Action::IDLE);
    write_checkpoint(&dir, "ckpt_000020", &run_config(), E);
    s.refresh_checkpoints();
    assert_eq!(
        s.checkpoint_in_use(Team::Home).as_deref(),
        Some("ckpt_000020")
    );
    assert_eq!(s.agent_problem(Team::Home), None);
}

#[test]
fn a_checkpoint_stands_still_and_reports_when_the_sensors_no_longer_match() {
    let root = tempfile::tempdir().unwrap();
    let dir = make_run(root.path(), "r");
    write_checkpoint(&dir, "ckpt_000020", &run_config(), E);
    let mut s = Session::new(run_config(), 0);
    s.set_agent(Team::Home, checkpoint(&dir, "ckpt_000020"))
        .unwrap();
    let mut c = s.config().clone();
    c.sensors.rays = 12;
    s.apply_config(c).unwrap();
    run_ticks(&mut s, 20);
    assert_eq!(s.actions()[0], soccer_core::Action::IDLE);
    assert!(s.agent_problem(Team::Home).is_some());
    s.reset_config();
    run_ticks(&mut s, 20);
    assert!(s.state().players[0].body.vel.x > 1.0);
    assert_eq!(s.agent_problem(Team::Home), None);
}

#[test]
fn loading_a_runs_config_makes_it_the_one_sliders_reset_to() {
    let mut s = Session::new(soccer_core::Config::preset(1), 0);
    s.load_config(run_config()).unwrap();
    assert_eq!(s.config(), &run_config());
    let mut c = s.config().clone();
    c.physics.kick_impulse = 9.0;
    s.apply_config(c).unwrap();
    s.reset_config();
    assert_eq!(s.config(), &run_config());
}

#[test]
fn human_plays_one_player_and_the_teams_checkpoint_plays_the_teammate() {
    let root = tempfile::tempdir().unwrap();
    let dir = make_run(root.path(), "r");
    let mut config = run_config();
    config.rules.team_size = 2;
    write_checkpoint(&dir, "ckpt_000020", &config, E);
    let mut s = Session::new(config, 0);
    s.set_agent(Team::Home, checkpoint(&dir, "ckpt_000020"))
        .unwrap();
    s.set_human(Some(Team::Home));
    s.human.up = true;
    run_ticks(&mut s, 20);

    assert_eq!(s.human_player(), Some(0));
    assert_eq!(s.agent(Team::Home), &checkpoint(&dir, "ckpt_000020"));
    let p = &s.state().players;
    assert!(p[0].body.vel.y > 1.0, "Human moves up: {:?}", p[0].body.vel);
    assert!(p[0].body.vel.x.abs() < 0.5, "{:?}", p[0].body.vel);
    assert!(
        p[1].body.vel.x > 1.0,
        "the teammate plays the Checkpoint: {:?}",
        p[1].body.vel
    );
}

#[test]
fn a_checkpoint_warns_but_plays_on_when_the_observations_mean_something_else() {
    let root = tempfile::tempdir().unwrap();
    let run = make_run(root.path(), "r");
    write_checkpoint_with_spec(&run, "ckpt_000001", &run_config(), E);
    let mut s = Session::new(run_config(), 0);
    s.set_agent(Team::Home, checkpoint(&run, "ckpt_000001"))
        .unwrap();
    run_ticks(&mut s, 8);
    assert_eq!(
        s.agent_warning(Team::Home),
        None,
        "trained with these sensors"
    );

    // Sector Rays: same Observation length, different meaning.
    let mut c = s.config().clone();
    c.sensors.ray_shape = soccer_core::RayShape::Sector;
    s.apply_config(c).unwrap();
    run_ticks(&mut s, 8);
    let warning = s.agent_warning(Team::Home).expect("a warning");
    assert!(warning.contains("ray_shape"), "{warning}");
    assert_eq!(s.agent_problem(Team::Home), None, "it still plays");
    assert!(
        s.state().players[0].body.vel.x > 0.0,
        "and keeps running East"
    );

    s.reset_config();
    run_ticks(&mut s, 8);
    assert_eq!(s.agent_warning(Team::Home), None);
}

#[test]
fn an_old_checkpoint_without_a_spec_gives_no_warning() {
    let root = tempfile::tempdir().unwrap();
    let run = make_run(root.path(), "r");
    write_checkpoint(&run, "ckpt_000001", &run_config(), E);
    let mut s = Session::new(run_config(), 0);
    s.set_agent(Team::Home, checkpoint(&run, "ckpt_000001"))
        .unwrap();
    let mut c = s.config().clone();
    c.sensors.ray_shape = soccer_core::RayShape::Sector;
    s.apply_config(c).unwrap();
    run_ticks(&mut s, 8);
    assert_eq!(s.agent_warning(Team::Home), None);
}
