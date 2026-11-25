//! Simulation core for ai-soccer: physics, rules, Rays and Observations.
//! No graphics or Python dependencies (see docs/SPEC.md §1).

mod action;
pub mod agents;
mod batch;
pub mod config;
mod env;
pub mod observation;
pub mod policy;
mod sim;
mod vec2;

pub use action::{Action, MOVEMENT_OPTIONS, Movement};
pub use batch::BatchEnv;
pub use config::{Config, DT, MAX_TEAM_SIZE, RayShape, SIM_SECTIONS, TICKS_PER_SECOND};
pub use env::{Env, StepOutcome};
pub use sim::{Body, ConfigChange, Match, Player, Team, TickEvents};
pub use vec2::Vec2;
