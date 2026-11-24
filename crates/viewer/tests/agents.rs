use soccer_core::{Config, Team};
use viewer::{AgentChoice, Session};

#[test]
fn picker_offers_scripted_bot_random_and_human() {
    let labels: Vec<String> = AgentChoice::builtins().iter().map(|c| c.label()).collect();
    assert_eq!(labels, ["Scripted Bot", "Random", "Human"]);
}

#[test]
fn a_new_session_is_scripted_bot_vs_random() {
    let s = Session::new(Config::preset(1), 0);
    assert_eq!(s.agent(Team::Home), &AgentChoice::ScriptedBot);
    assert_eq!(s.agent(Team::Away), &AgentChoice::Random);
}

#[test]
fn only_one_team_can_be_human_at_a_time() {
    let mut s = Session::new(Config::preset(1), 0);
    s.set_agent(Team::Home, AgentChoice::Human).unwrap();
    s.set_agent(Team::Away, AgentChoice::Human).unwrap();
    assert_eq!(s.agent(Team::Away), &AgentChoice::Human);
    assert_eq!(s.agent(Team::Home), &AgentChoice::ScriptedBot);
}
