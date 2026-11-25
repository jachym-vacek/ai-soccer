//! Viewer front end: macroquad draws the Match, egui the controls.
//! All game logic lives in the `viewer` library (see `Session`).

mod render;

use egui_macroquad::egui;
use macroquad::prelude::*;
use render::{View, draw_match};
use soccer_core::{Config, Team};
use std::path::PathBuf;
use viewer::{AgentChoice, CheckpointFile, HumanInput, RatingEntry, Run, Session, list_runs};

const PANEL_WIDTH: f32 = 300.0;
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
    /// Why the last settings change was refused, if it was.
    settings_error: Option<String>,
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
            Ok(run) => match s.load_config(run.config.clone()) {
                Ok(()) => {
                    self.run = Some(run);
                    self.error = None;
                }
                Err(e) => self.error = Some(format!("{name}: {e}")),
            },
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
        settings_error: None,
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
                human_picker(ui, s);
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
                settings(ui, s, &mut ui_state.settings_error);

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
    } else if let Some(w) = s.agent_warning(team) {
        ui.colored_label(
            egui::Color32::from_rgb(255, 190, 110),
            format!("{team:?}: {w}"),
        );
    }
}

/// Which Team's first Player the Human takes over; its teammates keep the
/// Team's Agent.
fn human_picker(ui: &mut egui::Ui, s: &mut Session) {
    let label = |t: Option<Team>| match t {
        None => "Nobody".to_string(),
        Some(t) => format!("{t:?} (first Player)"),
    };
    let current = s.human_team();
    let mut picked = current;
    egui::ComboBox::from_label("Human plays")
        .selected_text(label(current))
        .show_ui(ui, |ui| {
            for t in [None, Some(Team::Home), Some(Team::Away)] {
                ui.selectable_value(&mut picked, t, label(t));
            }
        });
    if picked != current {
        s.set_human(picked);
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
fn settings(ui: &mut egui::Ui, s: &mut Session, error: &mut Option<String>) {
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
        slider(
            ui,
            &mut r.kickoff_spread_degrees,
            0.0..=360.0,
            "kickoff spread °",
        );
        slider(ui, &mut r.kickoff_jitter, 0.0..=2.0, "kickoff jitter");
        ui.label("Rule Switches: none in v1.");
    });
    egui::CollapsingHeader::new("Sensors").show(ui, |ui| {
        let sn = &mut c.sensors;
        ui.checkbox(&mut sn.occlusion, "Occlusion");
        let mut sector = sn.ray_shape == soccer_core::RayShape::Sector;
        if ui.checkbox(&mut sector, "Sector Rays").changed() {
            sn.ray_shape = if sector {
                soccer_core::RayShape::Sector
            } else {
                soccer_core::RayShape::Line
            };
        }
        ui.add(egui::Slider::new(&mut sn.rays, 4..=128).text("rays"));
        slider(ui, &mut sn.ray_max_range, 1.0..=60.0, "ray max range");
    });
    if c != *s.config() {
        *error = s.apply_config(c).err();
    }
    if let Some(n) = new_team_size {
        *error = s.set_team_size(n).err();
    }
    if ui.button("Reset settings").clicked() {
        s.reset_config();
        *error = None;
    }
    if let Some(e) = error {
        ui.colored_label(egui::Color32::LIGHT_RED, e.as_str());
    }
    ui.small("Settings affect only this Viewer's Match.");
}

fn slider(ui: &mut egui::Ui, v: &mut f32, range: std::ops::RangeInclusive<f32>, text: &str) {
    ui.add(egui::Slider::new(v, range).text(text));
}
