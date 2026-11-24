//! Simulation core for ai-soccer: physics, rules, Rays and Observations.
//! No graphics or Python dependencies (see docs/SPEC.md §1).

mod action;
pub mod config;
pub mod observation;
mod sim;
mod vec2;

pub use action::{Action, MOVEMENT_OPTIONS, Movement};
pub use config::{Config, DT, TICKS_PER_SECOND};
pub use sim::{Body, Match, Player, Team, TickEvents};
pub use vec2::Vec2;
