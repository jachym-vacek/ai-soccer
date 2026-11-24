//! The Viewer (docs/SPEC.md §5): runs soccer-core directly so Matches can be
//! watched and played. Everything here is graphics-free and testable; the
//! macroquad + egui front end lives in `main.rs`.

mod agent;
mod input;
mod overlay;
mod runs;
mod session;

pub use agent::AgentChoice;
pub use input::{HumanInput, STICK_DEAD_ZONE};
pub use overlay::{RayHit, RayView, ray_overlay};
pub use runs::{CheckpointFile, RatingEntry, Run, list_runs};
pub use session::Session;
