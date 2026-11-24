use soccer_core::{Action, Movement};
use viewer::HumanInput;

fn keys(up: bool, down: bool, left: bool, right: bool, kick: bool) -> HumanInput {
    HumanInput {
        up,
        down,
        left,
        right,
        kick,
        ..HumanInput::default()
    }
}

#[test]
fn no_input_is_standing_still() {
    assert_eq!(HumanInput::default().action(), Action::IDLE);
}

#[test]
fn keys_map_to_screen_directions_in_the_world_frame() {
    assert_eq!(
        keys(true, false, false, false, false).action().movement,
        Movement::N
    );
    assert_eq!(
        keys(false, true, false, false, false).action().movement,
        Movement::S
    );
    assert_eq!(
        keys(false, false, false, true, false).action().movement,
        Movement::E
    );
    assert_eq!(
        keys(true, false, true, false, false).action().movement,
        Movement::NW
    );
    assert_eq!(
        keys(false, true, false, true, false).action().movement,
        Movement::SE
    );
}

#[test]
fn opposite_keys_cancel_out() {
    assert_eq!(
        keys(true, true, true, true, false).action().movement,
        Movement::Stand
    );
}

#[test]
fn kick_key_kicks() {
    assert_eq!(
        keys(false, false, false, false, true).action(),
        Action {
            movement: Movement::Stand,
            kick: true
        }
    );
}

#[test]
fn gamepad_stick_moves_outside_the_dead_zone() {
    let pad = |x, y| HumanInput {
        stick: (x, y),
        ..HumanInput::default()
    };
    assert_eq!(pad(0.1, -0.15).action().movement, Movement::Stand);
    assert_eq!(pad(0.9, 0.0).action().movement, Movement::E);
    assert_eq!(pad(-0.6, -0.6).action().movement, Movement::SW);
}
