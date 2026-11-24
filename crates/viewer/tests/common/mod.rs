#![allow(dead_code)]
//! Fake training runs on disk, laid out like `python/ai_soccer/train.py` writes them.

use soccer_core::Config;
use soccer_core::observation::observation_len;
use std::path::{Path, PathBuf};

pub const RUN_CONFIG: &str = "[sensors]\nrays = 8\nframe_stack = 2\n\n\
[network]\nhidden = [256, 256]\nactivation = \"tanh\"\n\n[training]\nseed = 0\n\n\
[selfplay]\nelo_k = 16.0\n";

pub fn run_config() -> Config {
    Config::from_experiment_toml_str(RUN_CONFIG).unwrap()
}

/// A run folder `<root>/<name>` with `config.toml` and an empty `checkpoints/`.
pub fn make_run(root: &Path, name: &str) -> PathBuf {
    let dir = root.join(name);
    std::fs::create_dir_all(dir.join("checkpoints")).unwrap();
    std::fs::write(dir.join("config.toml"), RUN_CONFIG).unwrap();
    dir
}

/// Write `checkpoints/<name>.policy.bin`: a Policy for `config` that always
/// picks `movement` (index, in its mirrored frame) and always Kicks.
pub fn write_checkpoint(run: &Path, name: &str, config: &Config, movement: usize) {
    let obs_len = observation_len(config) as u32;
    let mut bias = [0.0f32; 11];
    bias[movement] = 50.0;
    bias[10] = 50.0;
    let mut b = b"AISP".to_vec();
    for v in [1u32, obs_len, 2, 9, 2, 1, obs_len, 11] {
        b.extend(v.to_le_bytes());
    }
    b.push(8);
    b.extend(b"identity");
    for _ in 0..obs_len * 11 {
        b.extend(0.0f32.to_le_bytes());
    }
    for x in bias {
        b.extend(x.to_le_bytes());
    }
    std::fs::write(
        run.join("checkpoints").join(format!("{name}.policy.bin")),
        b,
    )
    .unwrap();
}
