mod common;
use soccer_core::{Config, TICKS_PER_SECOND, Team};
use viewer::{HumanInput, Session};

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
    assert_eq!(s.state().ticks, s.state().config().match_ticks());
    assert_eq!(s.clock_seconds(), 0.0);
    s.advance(1.0);
    assert_eq!(s.state().ticks, s.state().config().match_ticks());

    s.new_match();
    assert!(!s.finished());
    assert_eq!(s.state().score, [0, 0]);
    assert_eq!(s.clock_seconds(), 60.0);
}

#[test]
fn human_on_either_team_moves_in_screen_directions() {
    for team in [Team::Home, Team::Away] {
        let mut s = session();
        s.set_human(Some(team));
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
    s.set_human(Some(Team::Home));
    s.paused = true;
    s.step_tick(); // Decision Step: Human standing still
    s.human = HumanInput {
        right: true,
        ..HumanInput::default()
    };
    s.step_tick();
    assert_eq!(s.actions()[0].movement, soccer_core::Movement::Stand);
    for _ in 0..s.state().config().rules.decision_interval_ticks {
        s.step_tick();
    }
    assert_eq!(s.actions()[0].movement, soccer_core::Movement::E);
}

#[test]
fn the_observation_history_does_not_depend_on_which_agent_plays() {
    use common::*;
    use soccer_core::Movement;
    use viewer::AgentChoice;
    let root = tempfile::tempdir().unwrap();
    let run = make_run(root.path(), "r");
    for name in ["ckpt_a", "ckpt_b"] {
        write_checkpoint(&run, name, &run_config(), Movement::E as usize);
    }
    let ckpt = |name: &str| AgentChoice::Checkpoint {
        run: run.clone(),
        name: name.into(),
    };
    // Two identical Sessions; one swaps Home's Checkpoint for an identical
    // one mid-Match. Both keep the same stacked Observation history.
    let (mut kept, mut swapped) = (Session::new(run_config(), 0), Session::new(run_config(), 0));
    for s in [&mut kept, &mut swapped] {
        s.set_agent(Team::Home, ckpt("ckpt_a")).unwrap();
        s.set_agent(Team::Away, AgentChoice::ScriptedBot).unwrap();
        s.advance(1.0);
    }
    swapped.set_agent(Team::Home, ckpt("ckpt_b")).unwrap();
    for _ in 0..7 {
        kept.step_tick();
        swapped.step_tick();
    }
    assert_eq!(
        kept.state().players[0].body,
        swapped.state().players[0].body
    );
    for p in 0..2 {
        assert_eq!(kept.observation(p), swapped.observation(p));
    }
    // The stack holds distinct frames: history, not a refill.
    let frame = soccer_core::observation::frame_len(kept.config());
    let obs = kept.observation(0);
    assert_ne!(&obs[..frame], &obs[obs.len() - frame..]);
}
