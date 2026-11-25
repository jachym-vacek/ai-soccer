//! The Viewer's Match and everything driving it, independent of graphics.

use crate::HumanInput;
use crate::agent::{self, Agent, AgentChoice};
use soccer_core::{Action, Config, Match, TICKS_PER_SECOND, Team};

/// Most Ticks simulated per [`Session::advance`] call, so a slow frame at
/// high speed cannot snowball.
const MAX_TICKS_PER_ADVANCE: f64 = 20_000.0;

pub struct Session {
    m: Match,
    choices: [AgentChoice; 2],
    agents: [Box<dyn Agent>; 2],
    seed: u64,
    /// The config the Viewer started with (or last loaded), restored by
    /// `reset_config`.
    base: Config,
    /// World-frame Actions currently being repeated, one per Player.
    actions: Vec<Action>,
    /// Ticks since the last Decision Step.
    since_decision: u32,
    /// Fractional Ticks owed by [`Session::advance`].
    owed: f64,
    pub paused: bool,
    /// Simulated seconds per real second.
    pub speed: f32,
    /// What the Human is currently pressing.
    pub human: HumanInput,
    /// The Team whose first Player the Human controls, if any.
    human_team: Option<Team>,
}

impl Session {
    /// A Scripted Bot (Home) vs Random (Away) Match at Kickoff.
    pub fn new(config: Config, seed: u64) -> Session {
        let choices = [AgentChoice::ScriptedBot, AgentChoice::Random];
        let m = Match::with_seed(&config, seed);
        Session {
            actions: vec![Action::IDLE; m.players.len()],
            m,
            agents: [
                agent::build(&choices[0], seed).expect("built-in Agent"),
                agent::build(&choices[1], seed + 1).expect("built-in Agent"),
            ],
            choices,
            seed,
            base: config,
            since_decision: 0,
            owed: 0.0,
            paused: false,
            speed: 1.0,
            human: HumanInput::default(),
            human_team: None,
        }
    }

    pub fn state(&self) -> &Match {
        &self.m
    }

    /// The world-frame Action each Player is currently repeating.
    pub fn actions(&self) -> &[Action] {
        &self.actions
    }

    pub fn agent(&self, team: Team) -> &AgentChoice {
        &self.choices[team.index()]
    }

    /// Give `team` a new Agent, which plays all of its Players except the
    /// Human's. If the Agent cannot be built (e.g. a Checkpoint file is
    /// missing or invalid), nothing changes.
    pub fn set_agent(&mut self, team: Team, choice: AgentChoice) -> Result<(), String> {
        let i = team.index();
        self.agents[i] = agent::build(&choice, self.seed + i as u64)?;
        self.choices[i] = choice;
        Ok(())
    }

    /// Let the Human control the first Player of `team` (or nobody); the
    /// rest of that Team keeps playing the Team's Agent.
    pub fn set_human(&mut self, team: Option<Team>) {
        self.human_team = team;
    }

    /// The Team whose first Player the Human controls, if any.
    pub fn human_team(&self) -> Option<Team> {
        self.human_team
    }

    /// The index of the Player the Human controls, if any.
    pub fn human_player(&self) -> Option<usize> {
        let team = self.human_team?;
        self.m.players.iter().position(|p| p.team == team)
    }

    /// Let follow-latest Agents pick up Checkpoints written since the last call.
    pub fn refresh_checkpoints(&mut self) {
        for a in &mut self.agents {
            a.refresh();
        }
    }

    /// The Checkpoint `team`'s Agent is playing, if it plays one.
    pub fn checkpoint_in_use(&self, team: Team) -> Option<String> {
        self.agents[team.index()].checkpoint()
    }

    /// Why `team`'s Agent cannot play properly right now, if it cannot.
    pub fn agent_problem(&self, team: Team) -> Option<String> {
        self.agents[team.index()].problem()
    }

    /// The Match timer ran out.
    pub fn finished(&self) -> bool {
        self.m.is_over()
    }

    /// Simulated seconds left on the Match clock.
    pub fn clock_seconds(&self) -> f32 {
        let left = self.m.config.match_ticks().saturating_sub(self.m.ticks);
        left as f32 / TICKS_PER_SECOND as f32
    }

    /// Start a fresh Match at Kickoff with the same Agents and settings.
    pub fn new_match(&mut self) {
        self.m.restart();
        self.actions = vec![Action::IDLE; self.m.players.len()];
        self.since_decision = 0;
        self.owed = 0.0;
    }

    /// The Viewer's own config: what its Match currently runs with. Never
    /// written anywhere, so changes affect this Match only.
    pub fn config(&self) -> &Config {
        &self.m.config
    }

    /// Run the Match with `config` from now on. Changes take effect
    /// immediately; a new Team size starts a new Match.
    pub fn apply_config(&mut self, config: Config) {
        if config.rules.team_size != self.m.config.rules.team_size {
            self.m.config = config;
            self.new_match();
            return;
        }
        if config.sensors.rays != self.m.config.sensors.rays {
            // Ray directions are fixed when a Match is built: rebuild it and
            // carry the State over.
            let mut m = Match::with_seed(&config, self.seed);
            m.ball = self.m.ball;
            m.players.clone_from(&self.m.players);
            m.score = self.m.score;
            m.ticks = self.m.ticks;
            self.m = m;
        } else {
            self.m.config = config;
        }
        self.since_decision %= self.m.config.rules.decision_interval_ticks;
    }

    /// Change the Team size and move to that Team size's preset Pitch and
    /// Kickoff formation (SPEC §2), keeping every other setting. Starts a
    /// new Match.
    pub fn set_team_size(&mut self, team_size: u32) {
        let preset = Config::preset(team_size);
        let mut c = self.m.config.clone();
        c.rules.team_size = preset.rules.team_size;
        c.physics.pitch_width = preset.physics.pitch_width;
        c.physics.pitch_height = preset.physics.pitch_height;
        c.physics.goal_width = preset.physics.goal_width;
        c.rules.kickoff_distance = preset.rules.kickoff_distance;
        c.rules.kickoff_spread_degrees = preset.rules.kickoff_spread_degrees;
        self.apply_config(c);
    }

    /// Use `config` (e.g. a run's frozen config, so its Checkpoints see the
    /// sensors they were trained with) and make it what `reset_config`
    /// returns to.
    pub fn load_config(&mut self, config: Config) {
        self.base = config.clone();
        self.apply_config(config);
    }

    /// Back to the config the Viewer started with (or last loaded).
    pub fn reset_config(&mut self) {
        self.apply_config(self.base.clone());
    }

    /// Advance by `real_seconds` of wall-clock time at the current speed.
    pub fn advance(&mut self, real_seconds: f32) {
        if self.paused {
            return;
        }
        self.owed += real_seconds as f64 * self.speed as f64 * TICKS_PER_SECOND as f64;
        let n = self.owed.floor().min(MAX_TICKS_PER_ADVANCE);
        self.owed = (self.owed - n).min(1.0);
        for _ in 0..n as u32 {
            self.step_tick();
        }
    }

    /// Simulate exactly one Tick (unless the Match is over), consulting the
    /// Agents first if it is a Decision Step.
    pub fn step_tick(&mut self) {
        if self.finished() {
            return;
        }
        if self.since_decision == 0 {
            let human_player = self.human_player();
            for (i, a) in self.actions.iter_mut().enumerate() {
                *a = if Some(i) == human_player {
                    self.human.action()
                } else {
                    let team = self.m.players[i].team;
                    self.agents[team.index()].act(&self.m, i)
                };
            }
        }
        self.m.tick(&self.actions);
        self.since_decision =
            (self.since_decision + 1) % self.m.config.rules.decision_interval_ticks;
    }
}
