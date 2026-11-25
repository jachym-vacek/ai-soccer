//! Built-in non-learning Agents: Random and the Scripted Bot (docs/SPEC.md §3).
//! Both return Actions in the Player's mirrored frame, like a Policy.

use crate::sim::Match;
use crate::{Action, MOVEMENT_OPTIONS, Movement, Vec2};

/// Small deterministic PRNG (SplitMix64), so results depend only on the seed.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform float in `[0, 1)`.
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    /// Uniform point in the disc of radius `r` around the origin.
    pub fn in_disc(&mut self, r: f32) -> Vec2 {
        loop {
            let v = Vec2::new(2.0 * self.next_f32() - 1.0, 2.0 * self.next_f32() - 1.0);
            if v.length_sq() <= 1.0 {
                return v * r;
            }
        }
    }
    /// Uniform integer in `0..n`.
    pub fn below(&mut self, n: u64) -> u64 {
        ((self.next_u64() as u128 * n as u128) >> 64) as u64
    }
}

/// Random Agent: a uniformly random Action.
pub fn random_action(rng: &mut Rng) -> Action {
    let i = rng.below((MOVEMENT_OPTIONS * 2) as u64) as usize;
    Action {
        movement: Movement::ALL[i / 2],
        kick: i % 2 == 1,
    }
}

/// Scripted Bot: move to a point behind the Ball (on the side away from the
/// opponent Goal), then run through it, Kicking when in reach and lined up.
pub fn scripted_bot_action(m: &Match, player: usize) -> Action {
    let ph = &m.config.physics;
    let me = &m.players[player];
    let s = me.team.attack_sign();
    let p = Vec2::new(me.body.pos.x * s, me.body.pos.y);
    let b = Vec2::new(m.ball.pos.x * s, m.ball.pos.y);
    let goal = Vec2::new(ph.pitch_width / 2.0, 0.0);
    let aim = (goal - b).normalized();
    let contact = ph.player_radius + ph.ball_radius;
    let to_ball = b - p;
    let lined_up = to_ball.normalized().dot(aim);

    let target = if lined_up > 0.9 {
        b // behind the Ball: push through it
    } else if (p - b).dot(aim) > -0.5 * contact {
        // Level with or in front of the Ball: detour around its side.
        let perp = Vec2::new(-aim.y, aim.x);
        let side = if (p - b).dot(perp) >= 0.0 { 1.0 } else { -1.0 };
        b - aim * (2.0 * contact) + perp * (side * 2.0 * contact)
    } else {
        b - aim * (contact + 0.3)
    };
    Action {
        movement: Movement::toward(target - p),
        kick: lined_up > 0.7 && m.ball_in_kick_reach(player),
    }
}
