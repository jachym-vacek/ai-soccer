//! Viewer front end: macroquad draws the Match, egui the controls.
//! All game logic lives in the `viewer` library (see `Session`).

use egui_macroquad::egui;
use macroquad::prelude::*;
use soccer_core::observation::RayKind;
use soccer_core::{Config, Match, Team};
use std::path::PathBuf;
use viewer::{
    AgentChoice, CheckpointFile, HumanInput, RatingEntry, Run, Session, list_runs, ray_overlay,
};

const PANEL_WIDTH: f32 = 300.0;
/// Drawn depth of each Goal behind its line, in metres.
const GOAL_DEPTH: f32 = 1.0;
/// How often (real seconds) to re-read the runs folder and follow-latest runs.
const REFRESH_SECONDS: f64 = 2.0;

fn window_conf() -> Conf {
    Conf {
        window_title: "ai-soccer Viewer".into(),
        window_width: 1360,
        window_height: 820,
        high_dpi: true,
        sample_count: 4,
        ..Default::default()
    }
}

/// Which Players' Rays to draw.
#[derive(Clone, Copy, PartialEq)]
enum RaysFor {
    Off,
    All,
    Player(usize),
}

struct Ui {
    rays: RaysFor,
    actions: bool,
    /// Folder holding the training runs (`runs/` by default).
    runs_root: PathBuf,
    runs: Vec<String>,
    /// The selected run: its config is applied and its Checkpoints listed.
    run: Option<Run>,
    checkpoints: Vec<CheckpointFile>,
    leaderboard: Vec<RatingEntry>,
    error: Option<String>,
    last_refresh: f64,
}

impl Ui {
    /// Re-read the runs folder and the selected run's Checkpoints and Ratings.
    fn refresh(&mut self) {
        self.runs = list_runs(&self.runs_root);
        if let Some(run) = &self.run {
            self.checkpoints = run.checkpoints();
            self.leaderboard = run.leaderboard();
        }
        self.last_refresh = get_time();
    }

    fn select_run(&mut self, s: &mut Session, name: &str) {
        match Run::open(&self.runs_root.join(name)) {
            Ok(run) => {
                s.load_config(run.config.clone());
                self.run = Some(run);
                self.error = None;
            }
            Err(e) => self.error = Some(e),
        }
        self.refresh();
    }
}

/// `viewer [RUNS_DIR] [RUN]`: where training runs live (default `runs`) and
/// optionally which run to select at start.
fn parse_args() -> (PathBuf, Option<String>) {
    let mut args = std::env::args().skip(1);
    let root = args
        .next()
        .map(PathBuf::from)
        .unwrap_or_else(|| "runs".into());
    (root, args.next())
}

#[macroquad::main(window_conf)]
async fn main() {
    let mut session = Session::new(Config::preset(1), 0);
    let (runs_root, initial_run) = parse_args();
    let mut ui_state = Ui {
        rays: RaysFor::Off,
        actions: false,
        runs_root,
        runs: vec![],
        run: None,
        checkpoints: vec![],
        leaderboard: vec![],
        error: None,
        last_refresh: 0.0,
    };
    ui_state.refresh();
    if let Some(name) = initial_run {
        ui_state.select_run(&mut session, &name);
    }
    let mut pad = gilrs::Gilrs::new().ok();

    loop {
        if get_time() - ui_state.last_refresh > REFRESH_SECONDS {
            ui_state.refresh();
            session.refresh_checkpoints();
        }
        let mut wants_keyboard = false;
        egui_macroquad::ui(|ctx| {
            controls(ctx, &mut session, &mut ui_state);
            wants_keyboard = ctx.wants_keyboard_input();
        });

        if !wants_keyboard {
            if is_key_pressed(KeyCode::P) {
                session.paused = !session.paused;
            }
            if is_key_pressed(KeyCode::N) && session.paused {
                session.step_tick();
            }
        }
        session.human = read_human(pad.as_mut(), !wants_keyboard);
        session.advance(get_frame_time().min(0.1));

        clear_background(Color::from_rgba(24, 28, 32, 255));
        let view = View::fit(session.state());
        draw_match(&view, &session, &ui_state);
        egui_macroquad::draw();
        next_frame().await;
    }
}

fn read_human(pad: Option<&mut gilrs::Gilrs>, keyboard: bool) -> HumanInput {
    let key = |codes: &[KeyCode]| keyboard && codes.iter().any(|&k| is_key_down(k));
    let mut h = HumanInput {
        up: key(&[KeyCode::W, KeyCode::Up]),
        down: key(&[KeyCode::S, KeyCode::Down]),
        left: key(&[KeyCode::A, KeyCode::Left]),
        right: key(&[KeyCode::D, KeyCode::Right]),
        kick: key(&[KeyCode::Space, KeyCode::J]),
        stick: (0.0, 0.0),
    };
    if let Some(g) = pad {
        while g.next_event().is_some() {}
        use gilrs::{Axis, Button};
        for (_, gp) in g.gamepads() {
            h.up |= gp.is_pressed(Button::DPadUp);
            h.down |= gp.is_pressed(Button::DPadDown);
            h.left |= gp.is_pressed(Button::DPadLeft);
            h.right |= gp.is_pressed(Button::DPadRight);
            h.kick |= gp.is_pressed(Button::South) || gp.is_pressed(Button::RightTrigger2);
            let s = (gp.value(Axis::LeftStickX), gp.value(Axis::LeftStickY));
            if s.0.hypot(s.1) > h.stick.0.hypot(h.stick.1) {
                h.stick = s;
            }
        }
    }
    h
}

// ---------------------------------------------------------------- controls

fn controls(ctx: &egui::Context, s: &mut Session, ui_state: &mut Ui) {
    egui::SidePanel::left("controls")
        .exact_width(PANEL_WIDTH)
        .resizable(false)
        .show(ctx, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                ui.heading("ai-soccer Viewer");
                ui.horizontal(|ui| {
                    let label = if s.paused { "Play (P)" } else { "Pause (P)" };
                    if ui.button(label).clicked() {
                        s.paused = !s.paused;
                    }
                    if ui
                        .add_enabled(s.paused, egui::Button::new("Step (N)"))
                        .clicked()
                    {
                        s.step_tick();
                    }
                    if ui.button("New Match").clicked() {
                        s.new_match();
                    }
                });
                ui.add(
                    egui::Slider::new(&mut s.speed, 0.1..=32.0)
                        .logarithmic(true)
                        .text("speed ×"),
                );

                ui.separator();
                run_picker(ui, s, ui_state);

                ui.separator();
                ui.label("Agents");
                for team in [Team::Home, Team::Away] {
                    agent_picker(ui, s, ui_state, team);
                }
                if let Some(e) = &ui_state.error {
                    ui.colored_label(egui::Color32::LIGHT_RED, e);
                }
                ui.small("Human: WASD / arrows to move, Space / J to Kick, or a gamepad.");

                ui.separator();
                ui.label("Overlays");
                egui::ComboBox::from_label("Rays")
                    .selected_text(rays_label(ui_state.rays))
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut ui_state.rays, RaysFor::Off, "Off");
                        ui.selectable_value(&mut ui_state.rays, RaysFor::All, "All Players");
                        for i in 0..s.state().players.len() {
                            let v = RaysFor::Player(i);
                            ui.selectable_value(&mut ui_state.rays, v, rays_label(v));
                        }
                    });
                if let RaysFor::Player(i) = ui_state.rays
                    && i >= s.state().players.len()
                {
                    ui_state.rays = RaysFor::Player(0);
                }
                ui.checkbox(&mut ui_state.actions, "Actions");

                ui.separator();
                settings(ui, s);

                ui.separator();
                leaderboard(ui, ui_state);
            });
        });
}

fn rays_label(r: RaysFor) -> String {
    match r {
        RaysFor::Off => "Off".into(),
        RaysFor::All => "All Players".into(),
        RaysFor::Player(i) => format!("Player {i}"),
    }
}

fn run_picker(ui: &mut egui::Ui, s: &mut Session, ui_state: &mut Ui) {
    let current = ui_state.run.as_ref().map(|r| r.name.clone());
    let mut picked = current.clone();
    egui::ComboBox::from_label("Run")
        .selected_text(current.as_deref().unwrap_or("(none)"))
        .show_ui(ui, |ui| {
            for name in &ui_state.runs {
                ui.selectable_value(&mut picked, Some(name.clone()), name);
            }
        });
    if ui_state.runs.is_empty() {
        ui.small(format!("No runs in {}", ui_state.runs_root.display()));
    }
    if picked != current
        && let Some(name) = picked
    {
        ui_state.select_run(s, &name);
    }
    if ui_state.run.is_some() {
        ui.small("The run's config is applied, so its Checkpoints see the sensors they were trained with.");
    }
}

fn agent_picker(ui: &mut egui::Ui, s: &mut Session, ui_state: &mut Ui, team: Team) {
    let current = s.agent(team).clone();
    let mut picked = current.clone();
    let mut text = current.label();
    if let AgentChoice::FollowLatest { .. } = current {
        let using = s.checkpoint_in_use(team);
        text = format!("{text} ({})", using.as_deref().unwrap_or("none yet"));
    }
    egui::ComboBox::from_label(format!("{team:?}"))
        .selected_text(text)
        .show_ui(ui, |ui| {
            for choice in AgentChoice::builtins() {
                let label = choice.label();
                ui.selectable_value(&mut picked, choice, label);
            }
            if let Some(run) = &ui_state.run {
                let latest = AgentChoice::FollowLatest {
                    run: run.dir.clone(),
                };
                let label = latest.label();
                ui.selectable_value(&mut picked, latest, label);
                for c in ui_state.checkpoints.iter().rev() {
                    let choice = AgentChoice::Checkpoint {
                        run: run.dir.clone(),
                        name: c.name.clone(),
                    };
                    ui.selectable_value(&mut picked, choice, &c.name);
                }
            }
        });
    if picked != current {
        ui_state.error = s.set_agent(team, picked).err();
    }
    if let Some(p) = s.agent_problem(team) {
        ui.colored_label(egui::Color32::YELLOW, format!("{team:?}: {p}"));
    }
}

fn leaderboard(ui: &mut egui::Ui, ui_state: &Ui) {
    let Some(run) = &ui_state.run else { return };
    egui::CollapsingHeader::new(format!("Leaderboard: {}", run.name))
        .default_open(true)
        .show(ui, |ui| {
            if ui_state.leaderboard.is_empty() {
                ui.label("No Ratings yet.");
                return;
            }
            let pct = |v: Option<f64>| v.map(|v| format!("{:.0}%", v * 100.0)).unwrap_or_default();
            egui::Grid::new("leaderboard").striped(true).show(ui, |ui| {
                for h in ["", "Elo", "vs Random", "vs Bot"] {
                    ui.strong(h);
                }
                ui.end_row();
                for r in &ui_state.leaderboard {
                    ui.label(&r.name);
                    ui.label(format!("{:.0}", r.elo));
                    ui.label(pct(r.win_rate_vs_random));
                    ui.label(pct(r.win_rate_vs_scripted_bot));
                    ui.end_row();
                }
            });
            ui.small("Win rates from the run's evaluation Matches when each Checkpoint was saved.");
        });
}

/// Sliders over a copy of the Viewer's config; never saved to disk.
fn settings(ui: &mut egui::Ui, s: &mut Session) {
    let mut c = s.config().clone();
    let mut new_team_size = None;
    egui::CollapsingHeader::new("Physics").show(ui, |ui| {
        let p = &mut c.physics;
        slider(ui, &mut p.pitch_width, 8.0..=60.0, "pitch width");
        slider(ui, &mut p.pitch_height, 6.0..=40.0, "pitch height");
        slider(ui, &mut p.goal_width, 1.0..=12.0, "goal width");
        slider(ui, &mut p.player_radius, 0.2..=1.5, "player radius");
        slider(ui, &mut p.ball_radius, 0.1..=1.0, "ball radius");
        slider(ui, &mut p.player_mass, 0.1..=5.0, "player mass");
        slider(ui, &mut p.ball_mass, 0.05..=2.0, "ball mass");
        slider(ui, &mut p.player_accel, 1.0..=60.0, "player accel");
        slider(ui, &mut p.player_max_speed, 0.5..=20.0, "player max speed");
        slider(ui, &mut p.ball_max_speed, 1.0..=50.0, "ball max speed");
        slider(ui, &mut p.player_damping, 0.0..=10.0, "player damping");
        slider(ui, &mut p.ball_damping, 0.0..=10.0, "ball damping");
        slider(ui, &mut p.wall_restitution, 0.0..=1.0, "wall restitution");
        slider(
            ui,
            &mut p.ball_player_restitution,
            0.0..=1.0,
            "ball–player restitution",
        );
        slider(
            ui,
            &mut p.player_player_restitution,
            0.0..=1.0,
            "player–player restitution",
        );
        slider(ui, &mut p.kick_reach, 0.0..=2.0, "kick reach");
        slider(ui, &mut p.kick_impulse, 0.0..=15.0, "kick impulse");
        slider(
            ui,
            &mut p.kick_cooldown_seconds,
            0.0..=2.0,
            "kick cooldown s",
        );
    });
    egui::CollapsingHeader::new("Rules").show(ui, |ui| {
        let r = &mut c.rules;
        let mut team_size = r.team_size;
        ui.add(egui::Slider::new(&mut team_size, 1..=5).text("team size (new Match)"));
        if team_size != r.team_size {
            new_team_size = Some(team_size);
        }
        slider(ui, &mut r.match_seconds, 10.0..=600.0, "match seconds");
        ui.add(
            egui::Slider::new(&mut r.decision_interval_ticks, 1..=30)
                .text("decision interval ticks"),
        );
        slider(
            ui,
            &mut r.stalemate_seconds,
            1.0..=60.0,
            "stalemate seconds",
        );
        slider(
            ui,
            &mut r.stalemate_distance,
            0.0..=5.0,
            "stalemate distance",
        );
        slider(ui, &mut r.kickoff_distance, 1.0..=15.0, "kickoff distance");
        ui.label("Rule Switches: none in v1.");
    });
    egui::CollapsingHeader::new("Sensors").show(ui, |ui| {
        let sn = &mut c.sensors;
        ui.checkbox(&mut sn.occlusion, "Occlusion");
        ui.add(egui::Slider::new(&mut sn.rays, 4..=128).text("rays"));
        slider(ui, &mut sn.ray_max_range, 1.0..=60.0, "ray max range");
    });
    if c != *s.config() {
        s.apply_config(c);
    }
    if let Some(n) = new_team_size {
        s.set_team_size(n);
    }
    if ui.button("Reset settings").clicked() {
        s.reset_config();
    }
    ui.small("Settings affect only this Viewer's Match.");
}

fn slider(ui: &mut egui::Ui, v: &mut f32, range: std::ops::RangeInclusive<f32>, text: &str) {
    ui.add(egui::Slider::new(v, range).text(text));
}

// ---------------------------------------------------------------- drawing

/// World (metres, +y up) to screen (pixels, +y down).
struct View {
    cx: f32,
    cy: f32,
    scale: f32,
}

impl View {
    fn fit(m: &Match) -> View {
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

fn draw_match(v: &View, s: &Session, ui_state: &Ui) {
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
