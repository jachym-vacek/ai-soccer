mod common;
use common::*;
use soccer_core::agents::{Rng, random_action, scripted_bot_action};
use soccer_core::{Action, Env, MOVEMENT_OPTIONS, Match, Movement, Team, Vec2};
use std::collections::HashSet;

#[test]
fn random_agent_is_deterministic_per_seed_and_covers_every_action() {
    let draw = |seed| {
        let mut rng = Rng::new(seed);
        (0..2000)
            .map(|_| random_action(&mut rng))
            .collect::<Vec<_>>()
    };
    assert_eq!(draw(7), draw(7));
    assert_ne!(draw(7), draw(8));
    let seen: HashSet<Action> = draw(7).into_iter().collect();
    assert_eq!(seen.len(), MOVEMENT_OPTIONS * 2);
}

#[test]
fn scripted_bot_behind_the_ball_runs_at_it_and_kicks_in_reach() {
    let mut m = Match::new(&config(1));
    m.players[0].body.pos = Vec2::new(-3.0, 0.0);
    let a = scripted_bot_action(&m, 0);
    assert_eq!(a.movement, Movement::E);
    m.players[0].body.pos = Vec2::new(-0.9, 0.0);
    assert!(scripted_bot_action(&m, 0).kick);
}

#[test]
fn scripted_bot_in_front_of_the_ball_goes_around_it_without_kicking_toward_own_goal() {
    let mut m = Match::new(&config(1));
    // Home Player between the Ball and the opponent Goal, touching the Ball.
    m.players[0].body.pos = Vec2::new(0.9, 0.0);
    m.players[1].body.pos = Vec2::new(8.0, 6.0);
    let a = scripted_bot_action(&m, 0);
    assert!(!a.kick);
    assert_ne!(
        a.movement,
        Movement::W,
        "must not run straight through the Ball"
    );
}

fn bot_vs_idle_scores(bot_team: Team) -> bool {
    let cfg = config(1);
    let mut env = Env::new(&cfg);
    let p = cfg.players_per_match();
    let (mut obs, mut rew) = (
        vec![0.0; p * soccer_core::observation::observation_len(&cfg)],
        vec![0.0; p],
    );
    // The idle opponent stands aside: parked on the goal line it would block the Goal.
    let idle = 1 - bot_team.index();
    env.state_mut().players[idle].body.pos.y = 6.0;
    for _ in 0..15 * 20 {
        let actions: Vec<Action> = (0..p)
            .map(|i| {
                if env.state().players[i].team == bot_team {
                    scripted_bot_action(env.state(), i)
                } else {
                    Action::IDLE
                }
            })
            .collect();
        env.step(&actions, &mut obs, &mut rew);
        if env.state().score[bot_team.index()] > 0 {
            return true;
        }
    }
    false
}

#[test]
fn scripted_bot_scores_against_an_idle_opponent_from_either_side() {
    assert!(bot_vs_idle_scores(Team::Home));
    assert!(bot_vs_idle_scores(Team::Away));
}
