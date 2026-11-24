mod common;
use common::*;
use soccer_core::{Match, Team, Vec2};

#[test]
fn kickoff_puts_ball_at_centre_and_players_symmetric_and_equidistant() {
    for team_size in [1, 2, 3] {
        let cfg = config(team_size);
        let m = Match::new(&cfg);
        assert_eq!(m.ball.pos, Vec2::ZERO);
        assert_eq!(m.ball.vel, Vec2::ZERO);
        assert_eq!(m.score, [0, 0]);
        assert_eq!(m.players.len(), 2 * team_size as usize);
        let n = team_size as usize;
        for i in 0..n {
            let home = &m.players[i];
            let away = &m.players[n + i];
            assert_eq!(home.team, Team::Home);
            assert_eq!(away.team, Team::Away);
            assert!(home.body.pos.x < 0.0, "Home starts on the left");
            // Away Player i is the mirror image of Home Player i.
            assert!(approx(away.body.pos.x, -home.body.pos.x, 1e-6));
            assert!(approx(away.body.pos.y, home.body.pos.y, 1e-6));
            for p in [home, away] {
                assert!(approx(p.body.pos.length(), cfg.rules.kickoff_distance, 1e-4));
                assert_eq!(p.body.vel, Vec2::ZERO);
                assert_eq!(p.kick_cooldown, 0);
            }
        }
    }
}

#[test]
fn nobody_has_possession_at_kickoff() {
    let cfg = config(1);
    let m = Match::new(&cfg);
    for i in 0..m.players.len() {
        assert!(!m.ball_in_kick_reach(i));
    }
}
