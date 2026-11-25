//! Observation of one Player for one frame (docs/SPEC.md §3 "Observation").
//!
//! Everything is expressed in the Player's mirrored frame, in which its Team
//! attacks toward +x. Layout of one frame:
//!
//! ```text
//! [ray 0: wall, ball, teammate, opponent, own goal, opponent goal]
//! ...
//! [ray R-1: ...]
//! [body sense: vx / max_speed, vy / max_speed, ball in kick reach (0/1),
//!              remaining kick cooldown / full cooldown]
//! ```
//!
//! Ray k points at angle 2πk/R (ray 0 toward the opponent Goal, counter-
//! clockwise). Distances are measured from the Player's centre and divided by
//! `ray_max_range`; 1.0 means nothing of that kind within range.
//!
//! With `ray_shape = "sector"` (docs/adr/0003-sector-rays.md) Ray k covers
//! the wedge of angles within π/R of its direction. It reports, per kind, the
//! nearest thing whose width overlaps the wedge, at the distance to that
//! thing's nearest edge (for a Goal mouth: its nearest point inside the
//! wedge). Walls are measured along the wedge's centre line. Under Occlusion
//! a thing is hidden only if nearer things cover all of its width inside the
//! wedge.

use crate::config::SensorsConfig;
use crate::sim::Match;
use crate::{Config, RayShape, Vec2};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RayKind {
    Wall = 0,
    Ball = 1,
    Teammate = 2,
    Opponent = 3,
    OwnGoal = 4,
    OpponentGoal = 5,
}

pub const RAY_KINDS: usize = 6;
pub const BODY_SENSE_LEN: usize = 4;

impl RayKind {
    /// Every kind, in the order a Ray's slots hold them.
    pub const ALL: [RayKind; RAY_KINDS] = [
        RayKind::Wall,
        RayKind::Ball,
        RayKind::Teammate,
        RayKind::Opponent,
        RayKind::OwnGoal,
        RayKind::OpponentGoal,
    ];

    pub fn name(self) -> &'static str {
        match self {
            RayKind::Wall => "wall",
            RayKind::Ball => "ball",
            RayKind::Teammate => "teammate",
            RayKind::Opponent => "opponent",
            RayKind::OwnGoal => "own_goal",
            RayKind::OpponentGoal => "opponent_goal",
        }
    }
}

/// What one Ray of a Player's Observation reports, decoded.
#[derive(Clone, Debug, PartialEq)]
pub struct RayReading {
    /// Unit direction in the world frame.
    pub dir: Vec2,
    /// Half the angle the Ray covers, in radians: 0 for a line Ray, π / rays
    /// for a sector Ray.
    pub half_width: f32,
    /// Per [`RayKind`] (indexed by `kind as usize`): metres to the nearest
    /// thing of that kind the Ray sees, or `None` if none within range.
    pub distance: [Option<f32>; RAY_KINDS],
}

/// Version of the Observation layout described at the top of this module.
/// Bump it whenever the meaning of an Observation's numbers changes for the
/// same settings, so older Checkpoints are reported as incompatible.
pub const OBSERVATION_LAYOUT: u32 = 1;

/// The Observation signature: everything that decides what the numbers of a
/// stacked Observation mean, as stored with each Checkpoint. A Policy can
/// only be trusted under a config with the same spec. The Team size, the
/// Pitch and the rewards change the game, not the encoding, so they are not
/// part of it.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObservationSpec {
    pub layout: u32,
    /// Body Sense velocity is divided by it.
    pub player_max_speed: f32,
    pub sensors: SensorsConfig,
}

impl ObservationSpec {
    pub fn of(config: &Config) -> ObservationSpec {
        ObservationSpec {
            layout: OBSERVATION_LAYOUT,
            player_max_speed: config.physics.player_max_speed,
            sensors: config.sensors.clone(),
        }
    }

    /// The canonical text form, stored in Checkpoint files.
    pub fn to_toml(&self) -> String {
        toml::to_string(self).expect("an ObservationSpec serialises")
    }

    pub fn from_toml(s: &str) -> Result<ObservationSpec, String> {
        toml::from_str(s).map_err(|e| format!("Observation spec: {e}"))
    }

    /// `None` if Observations under `now` mean the same as under `self` (the
    /// spec a Policy was trained with); otherwise what differs, e.g.
    /// `sensors.ray_shape: trained with "line", now "sector"`.
    pub fn mismatch(&self, now: &ObservationSpec) -> Option<String> {
        let (a, b) = (flatten(self), flatten(now));
        let diffs: Vec<String> = a
            .iter()
            .filter(|(k, v)| b.iter().find(|(kb, _)| kb == k).map(|(_, vb)| vb) != Some(v))
            .map(|(k, v)| {
                let now = b
                    .iter()
                    .find(|(kb, _)| kb == k)
                    .map_or("missing".into(), |(_, vb)| vb.clone());
                format!("{k}: trained with {v}, now {now}")
            })
            .collect();
        (!diffs.is_empty()).then(|| diffs.join("; "))
    }
}

/// `(dotted key, TOML value)` for every leaf of a spec, in a fixed order.
fn flatten(spec: &ObservationSpec) -> Vec<(String, String)> {
    fn walk(prefix: &str, t: &toml::Table, out: &mut Vec<(String, String)>) {
        for (k, v) in t {
            let key = if prefix.is_empty() {
                k.clone()
            } else {
                format!("{prefix}.{k}")
            };
            match v {
                toml::Value::Table(inner) => walk(&key, inner, out),
                leaf => out.push((key, leaf.to_string())),
            }
        }
    }
    let table = toml::Table::try_from(spec).expect("an ObservationSpec serialises");
    let mut out = vec![];
    walk("", &table, &mut out);
    out
}

/// Length of one Observation frame (before frame stacking).
pub fn frame_len(config: &Config) -> usize {
    config.sensors.rays as usize * RAY_KINDS + BODY_SENSE_LEN
}

/// Length of a stacked Observation as given to a Policy.
pub fn observation_len(config: &Config) -> usize {
    frame_len(config) * config.sensors.frame_stack as usize
}

/// Start a stacked Observation afresh: write `player`'s current frame into
/// every slot of `stacked` (len = `observation_len`).
pub fn fill_stack(m: &Match, player: usize, stacked: &mut [f32]) {
    let frame = frame_len(&m.config);
    let (first, rest) = stacked.split_at_mut(frame);
    m.observe(player, first);
    for chunk in rest.chunks_exact_mut(frame) {
        chunk.copy_from_slice(first);
    }
}

/// Every Player's stacked Observation for one Match: what a Policy is given.
/// At the start every slot holds the Player's current frame; each Decision
/// Step drops the oldest frame and appends the current one. Read back oldest
/// first. Used by [`crate::Env`] in training and by the Viewer, so both build
/// Observations the same way.
#[derive(Clone, Debug)]
pub struct FrameStacks {
    frame: usize,
    stack: usize,
    /// Per Player, a ring of `stack` frames; a ring avoids shifting frames
    /// every Decision Step.
    frames: Vec<f32>,
    /// Ring index of the oldest frame (the same for every Player).
    head: usize,
}

impl FrameStacks {
    /// Stacks filled with every Player's current frame.
    pub fn new(m: &Match) -> FrameStacks {
        let mut s = FrameStacks {
            frame: 0,
            stack: 0,
            frames: vec![],
            head: 0,
        };
        s.reset(m);
        s
    }

    /// Start afresh (e.g. a new Match): every slot holds the current frame.
    pub fn reset(&mut self, m: &Match) {
        self.frame = frame_len(&m.config);
        self.stack = m.config.sensors.frame_stack as usize;
        let per = self.frame * self.stack;
        self.frames.resize(m.players.len() * per, 0.0);
        self.head = 0;
        for (p, ring) in self.frames.chunks_exact_mut(per).enumerate() {
            fill_stack(m, p, ring);
        }
    }

    /// A Decision Step: overwrite every Player's oldest frame with its
    /// current one. If the Observation layout or the Players changed,
    /// start afresh instead.
    pub fn push(&mut self, m: &Match) {
        let per = self.frame * self.stack;
        if self.frame != frame_len(&m.config)
            || self.stack != m.config.sensors.frame_stack as usize
            || self.frames.len() != m.players.len() * per
        {
            self.reset(m);
            return;
        }
        let start = self.head * self.frame;
        for (p, ring) in self.frames.chunks_exact_mut(per).enumerate() {
            m.observe(p, &mut ring[start..start + self.frame]);
        }
        self.head = (self.head + 1) % self.stack;
    }

    /// Length of one stacked Observation.
    pub fn observation_len(&self) -> usize {
        self.frame * self.stack
    }

    /// Write `player`'s stacked Observation, oldest frame first, into `out`
    /// (len = [`observation_len`](Self::observation_len)).
    pub fn write_observation(&self, player: usize, out: &mut [f32]) {
        let per = self.observation_len();
        assert_eq!(out.len(), per);
        let ring = &self.frames[player * per..(player + 1) * per];
        // Oldest first: ring[head..] then ring[..head].
        let split = self.head * self.frame;
        let tail = per - split;
        out[..tail].copy_from_slice(&ring[split..]);
        out[tail..].copy_from_slice(&ring[..split]);
    }

    /// Write every Player's stacked Observation, Player by Player.
    pub fn write_all(&self, out: &mut [f32]) {
        let per = self.observation_len();
        assert_eq!(out.len(), self.frames.len());
        for (p, o) in out.chunks_exact_mut(per).enumerate() {
            self.write_observation(p, o);
        }
    }
}

pub(crate) fn ray_directions(rays: u32) -> Vec<Vec2> {
    (0..rays)
        .map(|k| {
            let a = std::f64::consts::TAU * k as f64 / rays as f64;
            Vec2::new(a.cos() as f32, a.sin() as f32)
        })
        .collect()
}

/// Distance along unit ray `d` from `o` to a circle, if it hits.
#[inline]
fn ray_circle(o: Vec2, d: Vec2, c: Vec2, r: f32) -> Option<f32> {
    let oc = c - o;
    let b = oc.dot(d);
    let c2 = oc.length_sq() - r * r;
    if c2 <= 0.0 {
        return Some(0.0); // origin inside the circle
    }
    if b <= 0.0 {
        return None;
    }
    let disc = b * b - c2;
    if disc < 0.0 {
        None
    } else {
        Some(b - disc.sqrt())
    }
}

impl Match {
    /// `player`'s Rays as its current Observation frame reports them.
    pub fn ray_readings(&self, player: usize) -> Vec<RayReading> {
        let sn = &self.config.sensors;
        let mut frame = vec![0.0; frame_len(&self.config)];
        self.observe(player, &mut frame);
        let sign = self.players[player].team.attack_sign();
        let half_width = match sn.ray_shape {
            RayShape::Line => 0.0,
            RayShape::Sector => std::f32::consts::PI / sn.rays as f32,
        };
        self.ray_dirs
            .iter()
            .zip(frame.as_chunks::<RAY_KINDS>().0)
            .map(|(d, slot)| RayReading {
                dir: Vec2::new(d.x * sign, d.y),
                half_width,
                distance: std::array::from_fn(|k| {
                    (slot[k] < 1.0).then_some(slot[k] * sn.ray_max_range)
                }),
            })
            .collect()
    }

    /// Write one Observation frame for `player` into `out` (len = `frame_len`).
    pub fn observe(&self, player: usize, out: &mut [f32]) {
        let cfg = &self.config;
        let ph = &cfg.physics;
        let sn = &cfg.sensors;
        assert_eq!(out.len(), frame_len(cfg));
        let me = &self.players[player];
        let s = me.team.attack_sign();
        let to_frame = |v: Vec2| Vec2::new(v.x * s, v.y);
        let o = to_frame(me.body.pos);
        let ball = to_frame(self.ball.pos);

        // Other Players in the mirrored frame, tagged teammate or opponent.
        let mut others = [(Vec2::ZERO, false); 64];
        let mut n_others = 0;
        for (i, p) in self.players.iter().enumerate() {
            if i != player {
                others[n_others] = (to_frame(p.body.pos), p.team == me.team);
                n_others += 1;
            }
        }
        let others = &others[..n_others];

        match sn.ray_shape {
            RayShape::Line => self.line_rays(o, ball, others, out),
            RayShape::Sector => self.sector_rays(o, ball, others, out),
        }

        let b = &mut out[sn.rays as usize * RAY_KINDS..];
        let v = to_frame(me.body.vel) * (1.0 / ph.player_max_speed);
        let full_cooldown = cfg.kick_cooldown_ticks().max(1) as f32;
        b[0] = v.x;
        b[1] = v.y;
        b[2] = if self.ball_in_kick_reach(player) {
            1.0
        } else {
            0.0
        };
        b[3] = me.kick_cooldown as f32 / full_cooldown;
    }

    /// Thin-line Rays: each reports what its centre line hits.
    fn line_rays(&self, o: Vec2, ball: Vec2, others: &[(Vec2, bool)], out: &mut [f32]) {
        let ph = &self.config.physics;
        let sn = &self.config.sensors;
        let (hw, hh, gh) = (
            ph.pitch_width / 2.0,
            ph.pitch_height / 2.0,
            ph.goal_width / 2.0,
        );
        let inv_range = 1.0 / sn.ray_max_range;
        for (k, &d) in self.ray_dirs.iter().enumerate() {
            let mut hit = [f32::INFINITY; RAY_KINDS];
            // Pitch boundary: the Player is always inside the rectangle.
            let tx = if d.x > 0.0 {
                (hw - o.x) / d.x
            } else if d.x < 0.0 {
                (-hw - o.x) / d.x
            } else {
                f32::INFINITY
            };
            let ty = if d.y > 0.0 {
                (hh - o.y) / d.y
            } else if d.y < 0.0 {
                (-hh - o.y) / d.y
            } else {
                f32::INFINITY
            };
            if tx < ty {
                let y = o.y + tx * d.y;
                let kind = if y.abs() > gh {
                    RayKind::Wall
                } else if d.x > 0.0 {
                    RayKind::OpponentGoal
                } else {
                    RayKind::OwnGoal
                };
                hit[kind as usize] = tx;
            } else {
                hit[RayKind::Wall as usize] = ty;
            }
            if let Some(t) = ray_circle(o, d, ball, ph.ball_radius) {
                hit[RayKind::Ball as usize] = t;
            }
            for &(c, mate) in others {
                if let Some(t) = ray_circle(o, d, c, ph.player_radius) {
                    let kind = if mate {
                        RayKind::Teammate
                    } else {
                        RayKind::Opponent
                    } as usize;
                    hit[kind] = hit[kind].min(t);
                }
            }
            let nearest = hit.iter().copied().fold(f32::INFINITY, f32::min);
            let slot = &mut out[k * RAY_KINDS..(k + 1) * RAY_KINDS];
            for (dst, &t) in slot.iter_mut().zip(&hit) {
                let visible = !sn.occlusion || t <= nearest;
                *dst = if visible {
                    (t * inv_range).min(1.0)
                } else {
                    1.0
                };
            }
        }
    }

    /// Sector Rays: each covers its whole wedge of the circle.
    fn sector_rays(&self, o: Vec2, ball: Vec2, others: &[(Vec2, bool)], out: &mut [f32]) {
        use std::f32::consts::{PI, TAU};
        let ph = &self.config.physics;
        let sn = &self.config.sensors;
        let (hw, hh, gh) = (
            ph.pitch_width / 2.0,
            ph.pitch_height / 2.0,
            ph.goal_width / 2.0,
        );
        let inv_range = 1.0 / sn.ray_max_range;
        let rays = sn.rays as usize;
        let half = PI / rays as f32;

        // Round things: (kind, centre angle, angular half-width, distance to
        // nearest edge). A Player inside a thing sees it in every direction.
        let mut round = [(0usize, 0.0f32, 0.0f32, 0.0f32); 65];
        let mut n_round = 0;
        let mut add = |kind: RayKind, c: Vec2, r: f32| {
            let rel = c - o;
            let dist = rel.length();
            round[n_round] = if dist <= r {
                (kind as usize, 0.0, PI, 0.0)
            } else {
                (
                    kind as usize,
                    rel.y.atan2(rel.x),
                    (r / dist).asin(),
                    dist - r,
                )
            };
            n_round += 1;
        };
        add(RayKind::Ball, ball, ph.ball_radius);
        for &(c, mate) in others {
            let kind = if mate {
                RayKind::Teammate
            } else {
                RayKind::Opponent
            };
            add(kind, c, ph.player_radius);
        }
        let round = &round[..n_round];
        // Goal mouths: (kind, x of the goal line, angles of both posts).
        let mouths = [(RayKind::OpponentGoal, hw), (RayKind::OwnGoal, -hw)].map(|(kind, x)| {
            let lo = Vec2::new(x, -gh) - o;
            let hi = Vec2::new(x, gh) - o;
            (kind as usize, x, lo.y.atan2(lo.x), hi.y.atan2(hi.x))
        });

        // Per wedge: candidates (kind, angle interval relative to the
        // wedge's centre, distance), and the round ones as occluders.
        let mut cand = [(0usize, 0.0f32, 0.0f32, 0.0f32); 68];
        let mut scratch = [(0.0f32, 0.0f32); 65];
        for (k, &d) in self.ray_dirs.iter().enumerate() {
            let a = TAU * k as f32 / rays as f32;
            let mut n = 0;
            for &(kind, phi, w, dist) in round {
                let rel = wrap_angle(phi - a);
                let (lo, hi) = if w >= PI {
                    (-half, half)
                } else {
                    (rel - w, rel + w)
                };
                if lo < half && hi > -half {
                    cand[n] = (kind, lo.max(-half), hi.min(half), dist);
                    n += 1;
                }
            }
            let n_round_cand = n;
            for &(kind, x, p1, p2) in &mouths {
                let (r1, r2) = (wrap_angle(p1 - a), wrap_angle(p2 - a));
                if (r1 - r2).abs() > PI {
                    continue; // the mouth lies behind the wedge
                }
                let (lo, hi) = (r1.min(r2).max(-half), r1.max(r2).min(half));
                if lo >= hi {
                    continue;
                }
                // Nearest point of the mouth inside the wedge: the foot of the
                // perpendicular if it is inside, else the nearer wedge edge.
                let foot = Vec2::new(x, o.y.clamp(-gh, gh)) - o;
                let rel = wrap_angle(foot.y.atan2(foot.x) - a);
                let dist = if (lo..=hi).contains(&rel) {
                    foot.length()
                } else {
                    let edge = a + if rel < lo { lo } else { hi };
                    ((x - o.x) / edge.cos()).abs()
                };
                cand[n] = (kind, lo, hi, dist);
                n += 1;
            }
            // Wall along the centre line, unless that line enters a Goal mouth.
            let tx = if d.x > 0.0 {
                (hw - o.x) / d.x
            } else if d.x < 0.0 {
                (-hw - o.x) / d.x
            } else {
                f32::INFINITY
            };
            let ty = if d.y > 0.0 {
                (hh - o.y) / d.y
            } else if d.y < 0.0 {
                (-hh - o.y) / d.y
            } else {
                f32::INFINITY
            };
            if tx >= ty || (o.y + tx * d.y).abs() > gh {
                cand[n] = (RayKind::Wall as usize, 0.0, 0.0, tx.min(ty));
                n += 1;
            }

            let mut hit = [f32::INFINITY; RAY_KINDS];
            for (i, &(kind, lo, hi, dist)) in cand[..n].iter().enumerate() {
                if dist >= hit[kind] {
                    continue;
                }
                let hidden = sn.occlusion && {
                    let mut m = 0;
                    for (j, &(_, olo, ohi, odist)) in cand[..n_round_cand].iter().enumerate() {
                        if j != i && odist < dist {
                            scratch[m] = (olo, ohi);
                            m += 1;
                        }
                    }
                    covered(lo, hi, &mut scratch[..m])
                };
                if !hidden {
                    hit[kind] = dist;
                }
            }
            let slot = &mut out[k * RAY_KINDS..(k + 1) * RAY_KINDS];
            for (dst, &t) in slot.iter_mut().zip(&hit) {
                *dst = (t * inv_range).min(1.0);
            }
        }
    }
}

/// Angle wrapped into (−π, π].
fn wrap_angle(a: f32) -> f32 {
    use std::f32::consts::{PI, TAU};
    let a = (a + PI).rem_euclid(TAU) - PI;
    if a <= -PI { a + TAU } else { a }
}

/// Whether the intervals in `cover` together cover all of `[lo, hi]`.
fn covered(lo: f32, hi: f32, cover: &mut [(f32, f32)]) -> bool {
    cover.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut reach = lo;
    for &(clo, chi) in cover.iter() {
        if chi < reach {
            continue;
        }
        if clo > reach {
            return false;
        }
        reach = chi;
        if reach >= hi {
            return true;
        }
    }
    false
}
