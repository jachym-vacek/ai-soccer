use soccer_core::{Config, Team};
use viewer::{AgentChoice, Session};

#[test]
fn picker_offers_scripted_bot_and_random() {
    let labels: Vec<String> = AgentChoice::builtins().iter().map(|c| c.label()).collect();
    assert_eq!(labels, ["Scripted Bot", "Random"]);
}

#[test]
fn a_new_session_is_scripted_bot_vs_random() {
    let s = Session::new(Config::preset(1), 0);
    assert_eq!(s.agent(Team::Home), &AgentChoice::ScriptedBot);
    assert_eq!(s.agent(Team::Away), &AgentChoice::Random);
}

#[test]
fn the_human_takes_over_one_player_of_one_team_at_a_time() {
    let mut s = Session::new(Config::preset(3), 0);
    assert_eq!(s.human_player(), None);
    s.set_human(Some(Team::Home));
    assert_eq!(s.human_player(), Some(0));
    s.set_human(Some(Team::Away));
    assert_eq!(s.human_player(), Some(3));
    assert_eq!(
        s.agent(Team::Away),
        &AgentChoice::Random,
        "the Team keeps its Agent"
    );
}
