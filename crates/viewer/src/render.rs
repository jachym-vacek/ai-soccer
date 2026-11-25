//! Drawing the Pitch, Players, Ball, Rays and scoreboard with macroquad.

use crate::{PANEL_WIDTH, RaysFor, Ui};
use macroquad::prelude::*;
use soccer_core::observation::RayKind;
use soccer_core::{Match, Team};
use viewer::{AgentChoice, Session, ray_overlay};

/// Drawn depth of each Goal behind its line, in metres.
const GOAL_DEPTH: f32 = 1.0;

/// World (metres, +y up) to screen (pixels, +y down).
pub(crate) struct View {
    cx: f32,
    cy: f32,
    scale: f32,
}

impl View {
    pub(crate) fn fit(m: &Match) -> View {
        let ph = &m.config.physics;
        let left = PANEL_WIDTH + 20.0;
        let (w, h) = (screen_width() - left - 20.0, screen_height() - 100.0);
        let scale = (w / (ph.pitch_width + 2.0 * GOAL_DEPTH))
            .min(h / ph.pitch_height)
            .max(1.0);
        View {
            cx: left + w / 2.0,
            cy: 80.0 + h / 2.0,
            scale,
        }
    }
    fn pt(&self, p: soccer_core::Vec2) -> Vec2 {
        vec2(self.cx + p.x * self.scale, self.cy - p.y * self.scale)
    }
    fn len(&self, metres: f32) -> f32 {
        metres * self.scale
    }
}

const HOME: Color = Color::new(0.25, 0.55, 1.0, 1.0);
const AWAY: Color = Color::new(1.0, 0.35, 0.3, 1.0);

fn team_color(t: Team) -> Color {
    match t {
        Team::Home => HOME,
        Team::Away => AWAY,
    }
}

fn ray_color(k: RayKind) -> Color {
    match k {
        RayKind::Wall => Color::new(0.8, 0.8, 0.8, 0.8),
        RayKind::Ball => Color::new(1.0, 0.9, 0.2, 0.9),
        RayKind::Teammate => Color::new(0.3, 0.9, 1.0, 0.9),
        RayKind::Opponent => Color::new(1.0, 0.3, 0.9, 0.9),
        RayKind::OwnGoal => Color::new(1.0, 0.55, 0.1, 0.9),
        RayKind::OpponentGoal => Color::new(0.3, 1.0, 0.4, 0.9),
    }
}

pub(crate) fn draw_match(v: &View, s: &Session, ui_state: &Ui) {
    let m = s.state();
    let ph = &m.config.physics;
    let (hw, hh, gh) = (
        ph.pitch_width / 2.0,
        ph.pitch_height / 2.0,
        ph.goal_width / 2.0,
    );
    let line = Color::new(1.0, 1.0, 1.0, 0.7);

    // Pitch and Goals.
    let tl = v.pt(soccer_core::Vec2::new(-hw, hh));
    draw_rectangle(
        tl.x,
        tl.y,
        v.len(2.0 * hw),
        v.len(2.0 * hh),
        Color::from_rgba(46, 112, 58, 255),
    );
    for (sx, team) in [(-1.0, Team::Home), (1.0, Team::Away)] {
        // The Goal at x = sx·hw is defended by `team`.
        let x0 = if sx < 0.0 { -hw - GOAL_DEPTH } else { hw };
        let g = v.pt(soccer_core::Vec2::new(x0, gh));
        let mut c = team_color(team);
        c.a = 0.35;
        draw_rectangle(g.x, g.y, v.len(GOAL_DEPTH), v.len(2.0 * gh), c);
    }
    draw_rectangle_lines(tl.x, tl.y, v.len(2.0 * hw), v.len(2.0 * hh), 3.0, line);
    let top = v.pt(soccer_core::Vec2::new(0.0, hh));
    let bottom = v.pt(soccer_core::Vec2::new(0.0, -hh));
    draw_line(top.x, top.y, bottom.x, bottom.y, 2.0, line);
    let c = v.pt(soccer_core::Vec2::ZERO);
    draw_circle_lines(
        c.x,
        c.y,
        v.len(m.config.rules.kickoff_distance.min(hh)),
        2.0,
        line,
    );
    for sx in [-hw, hw] {
        for sy in [-gh, gh] {
            let p = v.pt(soccer_core::Vec2::new(sx, sy));
            draw_circle(p.x, p.y, 4.0, WHITE);
        }
    }

    // Rays under the bodies.
    let rays_for: Vec<usize> = match ui_state.rays {
        RaysFor::Off => vec![],
        RaysFor::All => (0..m.players.len()).collect(),
        RaysFor::Player(i) => vec![i],
    };
    for i in rays_for {
        let o = m.players[i].body.pos;
        for ray in ray_overlay(m, i) {
            if ray.half_width > 0.0 {
                draw_sector_ray(v, o, &ray);
                continue;
            }
            let mut from = 0.0;
            for hit in &ray.hits {
                let a = v.pt(o + ray.dir * from);
                let b = v.pt(o + ray.dir * hit.distance);
                let col = ray_color(hit.kind);
                draw_line(a.x, a.y, b.x, b.y, 1.5, col);
                draw_circle(b.x, b.y, 3.0, col);
                from = hit.distance;
            }
        }
    }

    // Players.
    let human_team = [Team::Home, Team::Away]
        .into_iter()
        .find(|&t| *s.agent(t) == AgentChoice::Human);
    for (i, p) in m.players.iter().enumerate() {
        let c = v.pt(p.body.pos);
        let r = v.len(ph.player_radius);
        draw_circle_lines(
            c.x,
            c.y,
            v.len(ph.player_radius + ph.kick_reach),
            1.0,
            Color::new(1.0, 1.0, 1.0, 0.15),
        );
        draw_circle(c.x, c.y, r, team_color(p.team));
        let first_of_team = m.players.iter().position(|q| q.team == p.team) == Some(i);
        if human_team == Some(p.team) && first_of_team {
            draw_circle_lines(c.x, c.y, r + 3.0, 3.0, YELLOW);
        }
        let label = i.to_string();
        let d = measure_text(&label, None, 18, 1.0);
        draw_text(
            &label,
            c.x - d.width / 2.0,
            c.y + d.height / 2.0,
            18.0,
            WHITE,
        );

        if ui_state.actions {
            let a = s.actions()[i];
            let dir = a.movement.direction();
            if dir.length_sq() > 0.0 {
                let tip = v.pt(p.body.pos + dir * (ph.player_radius + 0.9));
                let base = v.pt(p.body.pos + dir * ph.player_radius);
                draw_line(base.x, base.y, tip.x, tip.y, 3.0, WHITE);
                draw_circle(tip.x, tip.y, 4.0, WHITE);
            }
            if a.kick {
                draw_circle_lines(c.x, c.y, r + 6.0, 2.0, ORANGE);
            }
        }
    }

    // Ball.
    let b = v.pt(m.ball.pos);
    draw_circle(b.x, b.y, v.len(ph.ball_radius), WHITE);
    draw_circle_lines(b.x, b.y, v.len(ph.ball_radius), 1.0, BLACK);

    // Score and clock.
    let secs = s.clock_seconds().ceil() as u32;
    let mut text = format!(
        "Home {}  :  {} Away     {}:{:02}",
        m.score[0],
        m.score[1],
        secs / 60,
        secs % 60
    );
    if s.finished() {
        text.push_str("   Full time");
    } else if s.paused {
        text.push_str("   Paused");
    }
    let d = measure_text(&text, None, 34, 1.0);
    draw_text(&text, v.cx - d.width / 2.0, 50.0, 34.0, WHITE);
}

/// A sector Ray: a faint wedge out to the nearest thing it reports, and an
/// arc at the distance of each thing, coloured by kind.
fn draw_sector_ray(v: &View, o: soccer_core::Vec2, ray: &viewer::RayView) {
    const ARC_SEGMENTS: usize = 4;
    let rotated = |a: f32| {
        let (sin, cos) = a.sin_cos();
        soccer_core::Vec2::new(
            ray.dir.x * cos - ray.dir.y * sin,
            ray.dir.x * sin + ray.dir.y * cos,
        )
    };
    let edges: Vec<soccer_core::Vec2> = (0..=ARC_SEGMENTS)
        .map(|j| rotated(ray.half_width * (2.0 * j as f32 / ARC_SEGMENTS as f32 - 1.0)))
        .collect();
    let c = v.pt(o);
    if let Some(first) = ray.hits.first() {
        let mut fill = ray_color(first.kind);
        fill.a = 0.12;
        for w in edges.windows(2) {
            let (a, b) = (
                v.pt(o + w[0] * first.distance),
                v.pt(o + w[1] * first.distance),
            );
            draw_triangle(c, a, b, fill);
        }
    }
    for hit in &ray.hits {
        let col = ray_color(hit.kind);
        for w in edges.windows(2) {
            let (a, b) = (v.pt(o + w[0] * hit.distance), v.pt(o + w[1] * hit.distance));
            draw_line(a.x, a.y, b.x, b.y, 2.0, col);
        }
    }
}
