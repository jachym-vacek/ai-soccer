use soccer_core::{Config, TICKS_PER_SECOND, Team};
use viewer::{AgentChoice, HumanInput, Session};

fn session() -> Session {
    Session::new(Config::preset(1), 0)
}

#[test]
fn real_time_runs_sixty_ticks_per_second_scaled_by_speed() {
    let mut s = session();
    s.advance(1.0);
    assert_eq!(s.state().ticks, TICKS_PER_SECOND);
    s.speed = 4.0;
    s.advance(0.5);
    assert_eq!(s.state().ticks, 3 * TICKS_PER_SECOND);
}

#[test]
fn paused_session_only_moves_by_single_steps() {
    let mut s = session();
    s.paused = true;
    s.advance(1.0);
    assert_eq!(s.state().ticks, 0);
    s.step_tick();
    assert_eq!(s.state().ticks, 1);
}

#[test]
fn scripted_bot_vs_random_plays_a_full_match_with_goals_then_stops() {
    let mut s = session();
    s.speed = 1000.0;
    let mut goals = 0;
    while !s.finished() {
        s.advance(0.1);
        goals = s.state().score.iter().sum::<u32>();
    }
    assert!(goals > 0, "the Scripted Bot should score against Random");
    assert_eq!(s.state().ticks, s.state().config.match_ticks());
    assert_eq!(s.clock_seconds(), 0.0);
    s.advance(1.0);
    assert_eq!(s.state().ticks, s.state().config.match_ticks());

    s.new_match();
    assert!(!s.finished());
    assert_eq!(s.state().score, [0, 0]);
    assert_eq!(s.clock_seconds(), 60.0);
}

#[test]
fn human_on_either_team_moves_in_screen_directions() {
    for team in [Team::Home, Team::Away] {
        let mut s = session();
        s.set_agent(team, AgentChoice::Human).unwrap();
        let player = s
            .state()
            .players
            .iter()
            .position(|p| p.team == team)
            .unwrap();
        let x0 = s.state().players[player].body.pos.x;
        s.human = HumanInput {
            right: true,
            ..HumanInput::default()
        };
        s.advance(0.5);
        assert!(s.state().players[player].body.pos.x > x0 + 0.5, "{team:?}");
    }
}

#[test]
fn agents_decide_only_on_decision_steps() {
    let mut s = session();
    s.set_agent(Team::Home, AgentChoice::Human).unwrap();
    s.paused = true;
    s.step_tick(); // Decision Step: Human standing still
    s.human = HumanInput {
        right: true,
        ..HumanInput::default()
    };
    s.step_tick();
    assert_eq!(s.actions()[0].movement, soccer_core::Movement::Stand);
    for _ in 0..s.state().config.rules.decision_interval_ticks {
        s.step_tick();
    }
    assert_eq!(s.actions()[0].movement, soccer_core::Movement::E);
}
