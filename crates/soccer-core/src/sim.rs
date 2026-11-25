//! One Match: the full simulation State, physics and rules (docs/SPEC.md §2).
//!
//! Coordinates are world-frame: the Pitch is centred on the origin, x along
//! its length. Home attacks right (+x), Away attacks left. Players are
//! confined to the Pitch rectangle; only the Ball can enter a Goal mouth.

use crate::agents::Rng;
use crate::config::{Config, DT};
use crate::{Action, Vec2};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Team {
    Home,
    Away,
}

impl Team {
    pub fn index(self) -> usize {
        self as usize
    }
    pub fn opponent(self) -> Team {
        match self {
            Team::Home => Team::Away,
            Team::Away => Team::Home,
        }
    }
    /// +1 if this Team attacks toward +x, −1 otherwise.
    pub fn attack_sign(self) -> f32 {
        match self {
            Team::Home => 1.0,
            Team::Away => -1.0,
        }
    }
    /// Convert an Action from this Team's mirrored frame to the world frame.
    pub fn to_world(self, a: Action) -> Action {
        match self {
            Team::Home => a,
            Team::Away => a.mirrored(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Body {
    pub pos: Vec2,
    pub vel: Vec2,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Player {
    pub body: Body,
    pub team: Team,
    /// Ticks until this Player may Kick again.
    pub kick_cooldown: u32,
}

/// What happened during one Tick.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TickEvents {
    /// The Team that scored a Goal this Tick (the Match is then at Kickoff).
    pub goal: Option<Team>,
    /// Bitmask of Player indices that Kicked the Ball this Tick.
    pub kicks: u64,
    pub stalemate_reset: bool,
    /// The Match timer ran out on this Tick.
    pub match_over: bool,
}

impl TickEvents {
    pub fn kicked(&self, player: usize) -> bool {
        self.kicks & (1 << player) != 0
    }
    /// The positions were reset to Kickoff during this Tick.
    pub fn kickoff(&self) -> bool {
        self.goal.is_some() || self.stalemate_reset
    }
}

/// What [`Match::set_config`] did to the running Match.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfigChange {
    /// The Match goes on from its current State under the new config.
    Continued,
    /// The Team size changed, so a new Match started at Kickoff.
    Restarted,
}

#[derive(Clone, Debug)]
pub struct Match {
    /// Read with [`Match::config`]; change with [`Match::set_config`], which
    /// keeps what is derived from it (e.g. Ray directions) in step.
    pub(crate) config: Config,
    pub ball: Body,
    /// Home Players first, then Away Players, `team_size` each.
    pub players: Vec<Player>,
    /// Goals for [Home, Away].
    pub score: [u32; 2],
    /// Ticks elapsed since the first Kickoff.
    pub ticks: u32,
    stalemate_anchor: Vec2,
    stalemate_ticks: u32,
    pub(crate) ray_dirs: Vec<Vec2>,
    /// Draws the Kickoff jitter.
    rng: Rng,
}

impl Match {
    /// A Match at Kickoff whose Kickoff jitter is drawn from seed 0.
    pub fn new(config: &Config) -> Match {
        Match::with_seed(config, 0)
    }

    /// A Match at Kickoff; `seed` drives its Kickoff jitter, so the same
    /// seed and Actions give identical trajectories.
    pub fn with_seed(config: &Config, seed: u64) -> Match {
        let n = config.players_per_team();
        assert!(2 * n <= 64, "at most 64 Players per Match");
        let mut players = Vec::with_capacity(2 * n);
        for team in [Team::Home, Team::Away] {
            for _ in 0..n {
                players.push(Player {
                    body: Body::default(),
                    team,
                    kick_cooldown: 0,
                });
            }
        }
        let mut m = Match {
            config: config.clone(),
            ball: Body::default(),
            players,
            score: [0, 0],
            ticks: 0,
            stalemate_anchor: Vec2::ZERO,
            stalemate_ticks: 0,
            ray_dirs: crate::observation::ray_directions(config.sensors.rays),
            rng: Rng::new(seed),
        };
        m.kickoff();
        m
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Run with `config` from now on. A Match keeps its State, stalemate
    /// timer and Kickoff-jitter stream; settings that only matter at a
    /// Kickoff (e.g. its formation) apply from the next one. A new Team size
    /// restarts the Match, continuing the jitter stream. An invalid `config`
    /// is rejected and the Match left as it was.
    pub fn set_config(&mut self, config: Config) -> Result<ConfigChange, String> {
        config.validate()?;
        if config.rules.team_size != self.config.rules.team_size {
            self.config = config;
            self.restart();
            return Ok(ConfigChange::Restarted);
        }
        if config.sensors.rays != self.config.sensors.rays {
            self.ray_dirs = crate::observation::ray_directions(config.sensors.rays);
        }
        self.config = config;
        Ok(ConfigChange::Continued)
    }

    /// Start a new Match at Kickoff with the same config, continuing this
    /// Match's random stream (so successive Matches get different jitter).
    pub fn restart(&mut self) {
        let rng = self.rng.clone();
        *self = Match::with_seed(&self.config, 0);
        self.rng = rng;
        self.kickoff();
    }

    /// Ball at centre, each Team's Players spread evenly over an arc of
    /// `kickoff_spread_degrees` on a circle of radius `kickoff_distance`
    /// around it, mirrored between Teams, everything at rest; then every body is
    /// nudged by an independent uniform offset within a disc of radius
    /// `kickoff_jitter`, so neither side is an exact mirror of the other.
    pub fn kickoff(&mut self) {
        let n = self.config.players_per_team();
        let d = self.config.rules.kickoff_distance;
        let spread = self.config.rules.kickoff_spread_degrees.to_radians();
        for (i, p) in self.players.iter_mut().enumerate() {
            let k = i % n;
            let offset = if n > 1 {
                (k as f32 / (n - 1) as f32 - 0.5) * spread
            } else {
                0.0
            };
            let home_pos = Vec2::new(-d * offset.cos(), d * offset.sin());
            p.body.pos = match p.team {
                Team::Home => home_pos,
                Team::Away => home_pos.mirror_x(),
            };
            p.body.vel = Vec2::ZERO;
            p.kick_cooldown = 0;
        }
        self.ball = Body::default();
        let jitter = self.config.rules.kickoff_jitter;
        if jitter > 0.0 {
            self.ball.pos = self.rng.in_disc(jitter);
            for p in &mut self.players {
                p.body.pos += self.rng.in_disc(jitter);
            }
        }
        self.stalemate_anchor = self.ball.pos;
        self.stalemate_ticks = 0;
    }

    pub fn is_over(&self) -> bool {
        self.ticks >= self.config.match_ticks()
    }

    /// Distance between the Player's edge and the Ball's edge.
    pub fn ball_gap(&self, player: usize) -> f32 {
        let ph = &self.config.physics;
        (self.ball.pos - self.players[player].body.pos).length() - ph.player_radius - ph.ball_radius
    }

    pub fn ball_in_kick_reach(&self, player: usize) -> bool {
        self.ball_gap(player) <= self.config.physics.kick_reach
    }

    /// Advance one Tick. `actions` are in the world frame, one per Player.
    pub fn tick(&mut self, actions: &[Action]) -> TickEvents {
        assert_eq!(actions.len(), self.players.len());
        let mut ev = TickEvents::default();
        let ph = &self.config.physics;

        // Movement.
        for (p, a) in self.players.iter_mut().zip(actions) {
            p.kick_cooldown = p.kick_cooldown.saturating_sub(1);
            p.body.vel += a.movement.direction() * (ph.player_accel * DT);
        }

        // Kicks: fixed impulse along Player centre → Ball centre.
        let reach = ph.player_radius + ph.ball_radius + ph.kick_reach;
        let cooldown = self.config.kick_cooldown_ticks();
        for (i, (p, a)) in self.players.iter_mut().zip(actions).enumerate() {
            if !a.kick || p.kick_cooldown > 0 {
                continue;
            }
            let d = self.ball.pos - p.body.pos;
            if d.length_sq() <= reach * reach {
                self.ball.vel += d.normalized() * (ph.kick_impulse / ph.ball_mass);
                p.kick_cooldown = cooldown;
                ev.kicks |= 1 << i;
            }
        }

        // Damping, speed limits, integration.
        let player_keep = (1.0 - ph.player_damping * DT).max(0.0);
        let ball_keep = (1.0 - ph.ball_damping * DT).max(0.0);
        for p in &mut self.players {
            p.body.vel = clamp_speed(p.body.vel * player_keep, ph.player_max_speed);
            p.body.pos += p.body.vel * DT;
        }
        self.ball.vel = clamp_speed(self.ball.vel * ball_keep, ph.ball_max_speed);
        self.ball.pos += self.ball.vel * DT;

        // Collisions.
        let n = self.players.len();
        for i in 0..n {
            for j in (i + 1)..n {
                let (a, b) = self.players.split_at_mut(j);
                collide(
                    &mut a[i].body,
                    ph.player_radius,
                    ph.player_mass,
                    &mut b[0].body,
                    ph.player_radius,
                    ph.player_mass,
                    ph.player_player_restitution,
                );
            }
        }
        for p in &mut self.players {
            collide(
                &mut p.body,
                ph.player_radius,
                ph.player_mass,
                &mut self.ball,
                ph.ball_radius,
                ph.ball_mass,
                ph.ball_player_restitution,
            );
        }
        let (hw, hh) = (ph.pitch_width / 2.0, ph.pitch_height / 2.0);
        for p in &mut self.players {
            box_walls(&mut p.body, ph.player_radius, hw, hh, ph.wall_restitution);
        }
        ball_walls(
            &mut self.ball,
            ph.ball_radius,
            hw,
            hh,
            ph.goal_width / 2.0,
            ph.wall_restitution,
        );

        // Goal: the Ball fully across a goal line (only possible inside a mouth).
        let r = ph.ball_radius;
        if self.ball.pos.x - r > hw {
            ev.goal = Some(Team::Home);
        } else if self.ball.pos.x + r < -hw {
            ev.goal = Some(Team::Away);
        }
        if let Some(team) = ev.goal {
            self.score[team.index()] += 1;
            self.kickoff();
        } else {
            // Stalemate Reset: Ball stayed near one spot for too long.
            let dist = self.config.rules.stalemate_distance;
            if (self.ball.pos - self.stalemate_anchor).length_sq() > dist * dist {
                self.stalemate_anchor = self.ball.pos;
                self.stalemate_ticks = 0;
            } else {
                self.stalemate_ticks += 1;
                if self.stalemate_ticks >= self.config.stalemate_ticks() {
                    ev.stalemate_reset = true;
                    self.kickoff();
                }
            }
        }

        self.ticks += 1;
        ev.match_over = self.is_over();
        ev
    }
}

fn clamp_speed(v: Vec2, max: f32) -> Vec2 {
    let l2 = v.length_sq();
    if l2 > max * max {
        v * (max / l2.sqrt())
    } else {
        v
    }
}

/// Resolve an overlap between two circles: push apart by inverse mass and
/// apply a restitution impulse along the contact normal if approaching.
fn collide(a: &mut Body, ra: f32, ma: f32, b: &mut Body, rb: f32, mb: f32, e: f32) {
    let d = b.pos - a.pos;
    let r = ra + rb;
    let dist2 = d.length_sq();
    if dist2 >= r * r {
        return;
    }
    let dist = dist2.sqrt();
    let n = if dist > 1e-6 {
        d * (1.0 / dist)
    } else {
        Vec2::new(1.0, 0.0)
    };
    let (ia, ib) = (1.0 / ma, 1.0 / mb);
    let corr = n * ((r - dist) / (ia + ib));
    a.pos -= corr * ia;
    b.pos += corr * ib;
    let vn = (b.vel - a.vel).dot(n);
    if vn < 0.0 {
        let j = -(1.0 + e) * vn / (ia + ib);
        a.vel -= n * (j * ia);
        b.vel += n * (j * ib);
    }
}

/// Keep a circle inside the Pitch rectangle, bouncing off walls.
fn box_walls(b: &mut Body, r: f32, hw: f32, hh: f32, e: f32) {
    wall_axis(&mut b.pos.x, &mut b.vel.x, hw - r, e);
    wall_axis(&mut b.pos.y, &mut b.vel.y, hh - r, e);
}

fn wall_axis(pos: &mut f32, vel: &mut f32, limit: f32, e: f32) {
    if *pos > limit {
        *pos = limit;
        if *vel > 0.0 {
            *vel = -*vel * e;
        }
    } else if *pos < -limit {
        *pos = -limit;
        if *vel < 0.0 {
            *vel = -*vel * e;
        }
    }
}

/// Like `box_walls`, but the end walls have Goal mouths of half-width `gh`:
/// a Ball whose centre is within the mouth passes the goal line, staying
/// between the Goal's side walls, and bounces off the posts.
fn ball_walls(b: &mut Body, r: f32, hw: f32, hh: f32, gh: f32, e: f32) {
    wall_axis(&mut b.pos.y, &mut b.vel.y, hh - r, e);
    if b.pos.x.abs() > hw {
        // Centre beyond the goal line: inside the Goal, bounded by its sides.
        wall_axis(&mut b.pos.y, &mut b.vel.y, gh - r, e);
    } else if b.pos.y.abs() > gh {
        wall_axis(&mut b.pos.x, &mut b.vel.x, hw - r, e);
    }
    // Posts are points at the ends of each Goal mouth.
    for sx in [-hw, hw] {
        for sy in [-gh, gh] {
            let d = b.pos - Vec2::new(sx, sy);
            let dist2 = d.length_sq();
            if dist2 < r * r && dist2 > 1e-12 {
                let dist = dist2.sqrt();
                let n = d * (1.0 / dist);
                b.pos += n * (r - dist);
                let vn = b.vel.dot(n);
                if vn < 0.0 {
                    b.vel -= n * ((1.0 + e) * vn);
                }
            }
        }
    }
}
