//! Human controls: keyboard and gamepad state mapped to an Action.

use soccer_core::{Action, Movement, Vec2};

/// Gamepad stick deflection below which the stick counts as centred.
pub const STICK_DEAD_ZONE: f32 = 0.3;

/// What the Human is pressing right now. Keys are screen directions
/// (up = toward +y in the world); `stick` is the gamepad's left stick with
/// +y up, in −1..=1.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HumanInput {
    pub up: bool,
    pub down: bool,
    pub left: bool,
    pub right: bool,
    pub kick: bool,
    pub stick: (f32, f32),
}

impl HumanInput {
    /// The requested Action in the world frame.
    pub fn action(&self) -> Action {
        let axis = |neg: bool, pos: bool| pos as i32 as f32 - neg as i32 as f32;
        let mut v = Vec2::new(axis(self.left, self.right), axis(self.down, self.up));
        let stick = Vec2::new(self.stick.0, self.stick.1);
        if stick.length() > STICK_DEAD_ZONE {
            v += stick;
        }
        Action {
            movement: Movement::toward(v),
            kick: self.kick,
        }
    }
}
