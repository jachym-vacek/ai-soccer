mod common;
use common::*;
use viewer::{Run, list_runs};

#[test]
fn runs_are_the_folders_with_a_frozen_config() {
    let root = tempfile::tempdir().unwrap();
    make_run(root.path(), "1v1-b");
    make_run(root.path(), "1v1-a");
    std::fs::create_dir(root.path().join("not-a-run")).unwrap();
    assert_eq!(list_runs(root.path()), ["1v1-a", "1v1-b"]);
    assert!(list_runs(&root.path().join("missing")).is_empty());
}

#[test]
fn a_run_carries_its_frozen_simulation_config() {
    let root = tempfile::tempdir().unwrap();
    let run = Run::open(&make_run(root.path(), "r")).unwrap();
    assert_eq!(run.name, "r");
    assert_eq!(run.config, run_config());
}

#[test]
fn checkpoints_are_listed_oldest_first_ignoring_partial_files() {
    let root = tempfile::tempdir().unwrap();
    let dir = make_run(root.path(), "r");
    let cfg = run_config();
    write_checkpoint(&dir, "ckpt_000040", &cfg, 1);
    write_checkpoint(&dir, "ckpt_000020", &cfg, 1);
    std::fs::write(
        dir.join("checkpoints/ckpt_000060.policy.bin.tmp"),
        b"partial",
    )
    .unwrap();
    std::fs::write(dir.join("checkpoints/ckpt_000040.pt"), b"torch").unwrap();
    let run = Run::open(&dir).unwrap();
    let names: Vec<String> = run.checkpoints().into_iter().map(|c| c.name).collect();
    assert_eq!(names, ["ckpt_000020", "ckpt_000040"]);
    assert_eq!(run.latest_checkpoint().unwrap().name, "ckpt_000040");
}

#[test]
fn leaderboard_comes_from_the_runs_ratings_in_rating_order() {
    let root = tempfile::tempdir().unwrap();
    let dir = make_run(root.path(), "r");
    let run = Run::open(&dir).unwrap();
    assert!(run.leaderboard().is_empty(), "no ratings yet");
    std::fs::write(
        dir.join("ratings.json"),
        r#"{"anchor": "random", "k": 16.0, "initial": 1000.0, "leaderboard": [
            {"name": "scripted_bot", "elo": 1471.67, "matches": 160},
            {"name": "ckpt_000060", "elo": 1059.63, "matches": 192, "iteration": 60,
             "win_rate_vs_random": 0.625, "win_rate_vs_scripted_bot": 0.0},
            {"name": "random", "elo": 1000.0, "matches": 160}]}"#,
    )
    .unwrap();
    let board = run.leaderboard();
    let names: Vec<&str> = board.iter().map(|r| r.name.as_str()).collect();
    assert_eq!(names, ["scripted_bot", "ckpt_000060", "random"]);
    assert_eq!(board[1].elo, 1059.63);
    assert_eq!(board[1].matches, 192);
    assert_eq!(board[1].win_rate_vs_random, Some(0.625));
    assert_eq!(board[0].win_rate_vs_random, None);
}

#[test]
fn a_run_whose_config_has_sections_the_viewer_does_not_know_still_opens() {
    let root = tempfile::tempdir().unwrap();
    let dir = make_run(root.path(), "r");
    let text = format!("{RUN_CONFIG}\n[eval]\nmatches = 64\n");
    std::fs::write(dir.join("config.toml"), text).unwrap();
    assert_eq!(Run::open(&dir).unwrap().config, run_config());
}
