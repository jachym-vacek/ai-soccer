//! Runs on disk, as written by `python/ai_soccer/runs.py` (docs/run-folder.md).
//! The Viewer reads `runs/<name>/config.toml` (frozen experiment config),
//! `runs/<name>/checkpoints/ckpt_NNNNNN.policy.bin` and `runs/<name>/ratings.json`.

use soccer_core::Config;
use std::path::{Path, PathBuf};

const POLICY_SUFFIX: &str = ".policy.bin";

/// Names of the runs under `root` (folders with a `config.toml`), sorted.
pub fn list_runs(root: &Path) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(root) else {
        return vec![];
    };
    let mut names: Vec<String> = entries
        .flatten()
        .filter(|e| e.path().join("config.toml").is_file())
        .filter_map(|e| e.file_name().into_string().ok())
        .collect();
    names.sort();
    names
}

#[derive(Clone, Debug, PartialEq)]
pub struct Run {
    pub name: String,
    pub dir: PathBuf,
    /// The simulation config the run was trained with.
    pub config: Config,
}

/// One exported Policy of a run.
#[derive(Clone, Debug, PartialEq)]
pub struct CheckpointFile {
    pub name: String,
    pub path: PathBuf,
}

/// One row of a run's Rating leaderboard.
#[derive(Clone, Debug, PartialEq, serde::Deserialize)]
pub struct RatingEntry {
    pub name: String,
    pub elo: f64,
    pub matches: u64,
    #[serde(default)]
    pub win_rate_vs_random: Option<f64>,
    #[serde(default)]
    pub win_rate_vs_scripted_bot: Option<f64>,
}

#[derive(serde::Deserialize)]
struct RatingsFile {
    leaderboard: Vec<RatingEntry>,
}

impl Run {
    pub fn open(dir: &Path) -> Result<Run, String> {
        let text = std::fs::read_to_string(dir.join("config.toml"))
            .map_err(|e| format!("{}: {e}", dir.display()))?;
        let config = Config::from_experiment_toml_str(&text)
            .map_err(|e| format!("{}: {e}", dir.display()))?;
        let name = dir
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        Ok(Run {
            name,
            dir: dir.to_path_buf(),
            config,
        })
    }

    /// The run's Checkpoints, oldest first. Re-reads the folder on every call.
    pub fn checkpoints(&self) -> Vec<CheckpointFile> {
        checkpoints_in(&self.dir)
    }

    pub fn latest_checkpoint(&self) -> Option<CheckpointFile> {
        self.checkpoints().pop()
    }

    /// The Rating leaderboard (best first), empty until the run has Ratings.
    pub fn leaderboard(&self) -> Vec<RatingEntry> {
        std::fs::read_to_string(self.dir.join("ratings.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<RatingsFile>(&s).ok())
            .map(|r| r.leaderboard)
            .unwrap_or_default()
    }
}

/// Checkpoint files of the run in `run_dir`, oldest first (names are
/// zero-padded iterations, so name order is age order).
pub(crate) fn checkpoints_in(run_dir: &Path) -> Vec<CheckpointFile> {
    let Ok(entries) = std::fs::read_dir(run_dir.join("checkpoints")) else {
        return vec![];
    };
    let mut out: Vec<CheckpointFile> = entries
        .flatten()
        .filter_map(|e| {
            let file = e.file_name().into_string().ok()?;
            let name = file.strip_suffix(POLICY_SUFFIX)?.to_string();
            Some(CheckpointFile {
                name,
                path: e.path(),
            })
        })
        .collect();
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}
