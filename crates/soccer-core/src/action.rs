//! Action: 9 movement options × Kick yes/no (docs/SPEC.md §3).

use crate::Vec2;

/// Movement option. Directions are compass-style in the frame the Action is
/// expressed in: `E` = +x, `N` = +y.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Movement {
    Stand = 0,
    E = 1,
    NE = 2,
    N = 3,
    NW = 4,
    W = 5,
    SW = 6,
    S = 7,
    SE = 8,
}

pub const MOVEMENT_OPTIONS: usize = 9;

impl Movement {
    pub const ALL: [Movement; MOVEMENT_OPTIONS] = [
        Movement::Stand,
        Movement::E,
        Movement::NE,
        Movement::N,
        Movement::NW,
        Movement::W,
        Movement::SW,
        Movement::S,
        Movement::SE,
    ];

    pub fn from_index(i: usize) -> Option<Movement> {
        Movement::ALL.get(i).copied()
    }

    /// Unit direction (zero for `Stand`).
    pub fn direction(self) -> Vec2 {
        const D: f32 = std::f32::consts::FRAC_1_SQRT_2;
        match self {
            Movement::Stand => Vec2::ZERO,
            Movement::E => Vec2::new(1.0, 0.0),
            Movement::NE => Vec2::new(D, D),
            Movement::N => Vec2::new(0.0, 1.0),
            Movement::NW => Vec2::new(-D, D),
            Movement::W => Vec2::new(-1.0, 0.0),
            Movement::SW => Vec2::new(-D, -D),
            Movement::S => Vec2::new(0.0, -1.0),
            Movement::SE => Vec2::new(D, -D),
        }
    }

    /// The same movement seen in the x-mirrored frame (E ↔ W).
    pub fn mirrored(self) -> Movement {
        match self {
            Movement::Stand => Movement::Stand,
            Movement::E => Movement::W,
            Movement::NE => Movement::NW,
            Movement::N => Movement::N,
            Movement::NW => Movement::NE,
            Movement::W => Movement::E,
            Movement::SW => Movement::SE,
            Movement::S => Movement::S,
            Movement::SE => Movement::SW,
        }
    }

    /// The movement option whose direction best matches `v` (`Stand` if `v` is tiny).
    pub fn toward(v: Vec2) -> Movement {
        if v.length_sq() < 1e-6 {
            return Movement::Stand;
        }
        let a = v.y.atan2(v.x).rem_euclid(std::f32::consts::TAU);
        let k = (a / std::f32::consts::FRAC_PI_4).round() as usize % 8;
        Movement::ALL[1 + k]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Action {
    pub movement: Movement,
    pub kick: bool,
}

impl Action {
    pub const IDLE: Action = Action {
        movement: Movement::Stand,
        kick: false,
    };

    pub fn mirrored(self) -> Action {
        Action {
            movement: self.movement.mirrored(),
            kick: self.kick,
        }
    }

    /// Decode from the (movement index, kick flag) pair used by the batched API.
    pub fn from_indices(movement: i64, kick: i64) -> Option<Action> {
        let movement = Movement::from_index(usize::try_from(movement).ok()?)?;
        let kick = match kick {
            0 => false,
            1 => true,
            _ => return None,
        };
        Some(Action { movement, kick })
    }
}
