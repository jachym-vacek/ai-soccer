//! Experiment configuration (docs/SPEC.md §4 "Configuration").
//!
//! A TOML file overrides any subset of fields on top of the preset for its
//! `rules.team_size`. Unknown keys are errors so typos never pass silently.

use serde::{Deserialize, Serialize};

pub const TICKS_PER_SECOND: u32 = 60;
pub const DT: f32 = 1.0 / TICKS_PER_SECOND as f32;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub physics: PhysicsConfig,
    pub rules: RulesConfig,
    pub sensors: SensorsConfig,
    pub rewards: RewardsConfig,
}

/// Distances in metres, speeds in m/s, times in seconds.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhysicsConfig {
    pub pitch_width: f32,
    pub pitch_height: f32,
    pub goal_width: f32,
    pub player_radius: f32,
    pub ball_radius: f32,
    pub player_mass: f32,
    pub ball_mass: f32,
    /// Acceleration a Player applies in its movement direction.
    pub player_accel: f32,
    pub player_max_speed: f32,
    pub ball_max_speed: f32,
    /// Linear damping (fraction of velocity lost per second).
    pub player_damping: f32,
    pub ball_damping: f32,
    pub wall_restitution: f32,
    pub ball_player_restitution: f32,
    pub player_player_restitution: f32,
    /// Kick reach, measured from the Player's edge to the Ball's edge.
    pub kick_reach: f32,
    /// Impulse (mass × velocity) given to the Ball by a Kick.
    pub kick_impulse: f32,
    pub kick_cooldown_seconds: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RulesConfig {
    pub team_size: u32,
    pub match_seconds: f32,
    /// Agents choose a new Action every this many Ticks.
    pub decision_interval_ticks: u32,
    /// Stalemate Reset after the Ball stayed within `stalemate_distance`
    /// of one spot for this long.
    pub stalemate_seconds: f32,
    pub stalemate_distance: f32,
    /// Distance of every Player from the Ball at Kickoff.
    pub kickoff_distance: f32,
    /// A Team's Players stand evenly spread over an arc of this many degrees
    /// around the Ball, centred on the line to their own Goal.
    pub kickoff_spread_degrees: f32,
    /// At every Kickoff, the Ball and each Player move by a random offset
    /// within a disc of this radius; 0 keeps the exact mirror symmetry.
    pub kickoff_jitter: f32,
    pub switches: RuleSwitches,
}

/// Optional rules, off by default. None exist in v1; add a `bool` field here
/// (with `#[serde(default)]`) and consult it from the simulation to add one.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RuleSwitches {}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SensorsConfig {
    pub rays: u32,
    pub ray_max_range: f32,
    pub occlusion: bool,
    pub frame_stack: u32,
    /// Thin lines, or wedges that each cover their whole share of the
    /// circle (docs/adr/0003-sector-rays.md).
    pub ray_shape: RayShape,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RayShape {
    /// A Ray sees only what its centre line hits; small things can fall
    /// between neighbouring Rays.
    #[default]
    Line,
    /// A Ray sees everything whose width overlaps its wedge of
    /// 360° / `rays`, so nothing within range falls between Rays.
    Sector,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RewardsConfig {
    /// Goal Reward: +goal for the scoring Team, −goal for the conceding Team.
    pub goal: f32,
    /// Shaping: weight × (decrease in Player–Ball distance) / Pitch diagonal.
    pub ball_proximity: f32,
    /// Shaping: weight × (Ball movement toward the opponent Goal) / Pitch width.
    pub ball_progress: f32,
    /// Shaping: weight per successful Kick. Keep at 0 (or tiny) for
    /// Self-play: it is not zero-sum, so two Players can farm it together by
    /// pinning the Ball between them and Kicking it back and forth.
    pub kick: f32,
}

/// The top-level sections of a [`Config`] in TOML: the simulation's part of
/// an experiment config. The Python side reads this list rather than keeping
/// its own (ADR-0004).
pub const SIM_SECTIONS: [&str; 4] = ["physics", "rules", "sensors", "rewards"];

/// Most Players a Team can have (a Match holds at most 64 Players).
pub const MAX_TEAM_SIZE: u32 = 32;

/// The settings that a Team size's preset chooses: the Pitch grows, and the
/// Kickoff formation widens, with the number of Players.
struct TeamSizeLayout {
    pitch_width: f32,
    pitch_height: f32,
    goal_width: f32,
    kickoff_distance: f32,
    kickoff_spread_degrees: f32,
}

fn layout(team_size: u32) -> TeamSizeLayout {
    let (pitch_width, pitch_height, goal_width, kickoff_distance, kickoff_spread_degrees) =
        match team_size {
            0 | 1 => (24.0, 16.0, 5.0, 4.0, 90.0),
            2 => (32.0, 20.0, 6.0, 5.0, 90.0),
            3 => (40.0, 26.0, 7.0, 6.0, 120.0),
            4 => (46.0, 30.0, 8.0, 7.0, 130.0),
            _ => (52.0, 34.0, 9.0, 8.0, 140.0),
        };
    TeamSizeLayout {
        pitch_width,
        pitch_height,
        goal_width,
        kickoff_distance,
        kickoff_spread_degrees,
    }
}

impl Config {
    /// Defaults for a Team size: the Pitch grows with the number of Players.
    pub fn preset(team_size: u32) -> Config {
        let TeamSizeLayout {
            pitch_width,
            pitch_height,
            goal_width,
            kickoff_distance,
            kickoff_spread_degrees,
        } = layout(team_size);
        Config {
            physics: PhysicsConfig {
                pitch_width,
                pitch_height,
                goal_width,
                player_radius: 0.5,
                ball_radius: 0.25,
                player_mass: 1.0,
                ball_mass: 0.25,
                player_accel: 20.0,
                player_max_speed: 6.0,
                ball_max_speed: 20.0,
                player_damping: 2.0,
                ball_damping: 0.6,
                wall_restitution: 0.6,
                ball_player_restitution: 0.4,
                player_player_restitution: 0.2,
                kick_reach: 0.3,
                kick_impulse: 3.5,
                kick_cooldown_seconds: 0.25,
            },
            rules: RulesConfig {
                team_size: team_size.max(1),
                match_seconds: 60.0,
                decision_interval_ticks: 4,
                stalemate_seconds: 10.0,
                stalemate_distance: 1.0,
                kickoff_distance,
                kickoff_spread_degrees,
                kickoff_jitter: 0.5,
                switches: RuleSwitches::default(),
            },
            sensors: SensorsConfig {
                rays: 32,
                ray_max_range: 30.0,
                occlusion: true,
                frame_stack: 3,
                ray_shape: RayShape::Line,
            },
            rewards: RewardsConfig {
                goal: 1.0,
                ball_proximity: 0.1,
                ball_progress: 0.1,
                kick: 0.0,
            },
        }
    }

    /// This config at another Team size: the preset Pitch and Kickoff
    /// formation for `team_size`, every other setting unchanged.
    pub fn with_team_size(&self, team_size: u32) -> Config {
        let l = layout(team_size);
        let mut c = self.clone();
        c.rules.team_size = team_size;
        c.physics.pitch_width = l.pitch_width;
        c.physics.pitch_height = l.pitch_height;
        c.physics.goal_width = l.goal_width;
        c.rules.kickoff_distance = l.kickoff_distance;
        c.rules.kickoff_spread_degrees = l.kickoff_spread_degrees;
        c
    }

    /// Parse a TOML experiment config, overriding the preset for its
    /// `rules.team_size` (default 1).
    pub fn from_toml_str(s: &str) -> Result<Config, String> {
        let user: toml::Table = toml::from_str(s).map_err(|e| e.to_string())?;
        let team_size = user
            .get("rules")
            .and_then(|r| r.get("team_size"))
            .map(|v| v.as_integer().ok_or("rules.team_size must be an integer"))
            .transpose()?
            .unwrap_or(1);
        let mut merged =
            toml::Table::try_from(Config::preset(team_size.clamp(0, u32::MAX as i64) as u32))
                .map_err(|e| e.to_string())?;
        merge(&mut merged, user);
        let config: Config = merged
            .try_into()
            .map_err(|e: toml::de::Error| e.to_string())?;
        config.validate()?;
        Ok(config)
    }

    /// Parse a whole experiment config (such as a Run's frozen `config.toml`),
    /// keeping only the [`SIM_SECTIONS`]; every other section (training
    /// settings and whatever else the Python side adds) is not ours to read.
    pub fn from_experiment_toml_str(s: &str) -> Result<Config, String> {
        let mut table: toml::Table = toml::from_str(s).map_err(|e| e.to_string())?;
        table.retain(|section, _| SIM_SECTIONS.contains(&section));
        Config::from_toml_str(&toml::to_string(&table).map_err(|e| e.to_string())?)
    }

    pub fn from_toml_file(path: impl AsRef<std::path::Path>) -> Result<Config, String> {
        let s = std::fs::read_to_string(path.as_ref()).map_err(|e| e.to_string())?;
        Config::from_toml_str(&s)
    }

    pub fn to_toml_string(&self) -> String {
        toml::to_string(self).expect("config serialises")
    }

    /// Whether a Match can run with this config.
    pub fn validate(&self) -> Result<(), String> {
        if !(1..=MAX_TEAM_SIZE).contains(&self.rules.team_size) {
            return Err(format!(
                "rules.team_size must be within 1..={MAX_TEAM_SIZE}"
            ));
        }
        if self.rules.decision_interval_ticks == 0 {
            return Err("rules.decision_interval_ticks must be >= 1".into());
        }
        if !(0.0..=360.0).contains(&self.rules.kickoff_spread_degrees) {
            return Err("rules.kickoff_spread_degrees must be within 0..=360".into());
        }
        if self.rules.kickoff_jitter < 0.0 {
            return Err("rules.kickoff_jitter must be >= 0".into());
        }
        if self.sensors.frame_stack == 0 || self.sensors.rays == 0 {
            return Err("sensors.rays and sensors.frame_stack must be >= 1".into());
        }
        if self.sensors.ray_shape == RayShape::Sector && self.sensors.rays < 4 {
            return Err("sensors.ray_shape = \"sector\" needs sensors.rays >= 4".into());
        }
        Ok(())
    }

    pub fn players_per_team(&self) -> usize {
        self.rules.team_size as usize
    }
    pub fn players_per_match(&self) -> usize {
        2 * self.players_per_team()
    }
    pub fn match_ticks(&self) -> u32 {
        (self.rules.match_seconds * TICKS_PER_SECOND as f32).round() as u32
    }
    /// Decision Steps in one full Match. The last one is cut short when the
    /// decision interval does not divide the Match's Ticks.
    pub fn decision_steps_per_match(&self) -> u32 {
        self.match_ticks()
            .div_ceil(self.rules.decision_interval_ticks)
    }
    pub fn kick_cooldown_ticks(&self) -> u32 {
        (self.physics.kick_cooldown_seconds * TICKS_PER_SECOND as f32).round() as u32
    }
    pub fn stalemate_ticks(&self) -> u32 {
        (self.rules.stalemate_seconds * TICKS_PER_SECOND as f32).round() as u32
    }
}

fn merge(base: &mut toml::Table, over: toml::Table) {
    for (k, v) in over {
        match (base.get_mut(&k), v) {
            (Some(toml::Value::Table(b)), toml::Value::Table(o)) => merge(b, o),
            (_, v) => {
                base.insert(k, v);
            }
        }
    }
}
