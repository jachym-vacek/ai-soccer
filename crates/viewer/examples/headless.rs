//! Play Viewer Matches without a window, e.g. to smoke-test a run's Checkpoints.
//!
//!     cargo run --release -p viewer --example headless -- RUN_DIR HOME AWAY [MATCHES]
//!
//! HOME / AWAY: `bot`, `random`, `latest`, or a Checkpoint name (`ckpt_000100`).
//! Uses the run's frozen config, exactly as the Viewer does when the run is selected.

use soccer_core::Team;
use std::path::PathBuf;
use viewer::{AgentChoice, Run, Session};

fn choice(run: &Run, s: &str) -> AgentChoice {
    match s {
        "bot" => AgentChoice::ScriptedBot,
        "random" => AgentChoice::Random,
        "latest" => AgentChoice::FollowLatest {
            run: run.dir.clone(),
        },
        name => AgentChoice::Checkpoint {
            run: run.dir.clone(),
            name: name.into(),
        },
    }
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        return Err("usage: headless RUN_DIR HOME AWAY [MATCHES]".into());
    }
    let run = Run::open(&PathBuf::from(&args[0]))?;
    let matches: u32 = args
        .get(3)
        .map_or(Ok(10), |n| n.parse())
        .map_err(|e| format!("{e}"))?;
    let mut s = Session::new(run.config.clone(), 0);
    s.set_agent(Team::Home, choice(&run, &args[1]))?;
    s.set_agent(Team::Away, choice(&run, &args[2]))?;
    for team in [Team::Home, Team::Away] {
        let using = s.checkpoint_in_use(team).unwrap_or_default();
        println!("{team:?}: {} {using}", s.agent(team).label());
    }
    let (mut wins, mut draws, mut losses, mut gf, mut ga) = (0, 0, 0, 0, 0);
    for _ in 0..matches {
        s.new_match();
        while !s.finished() {
            s.step_tick();
        }
        for team in [Team::Home, Team::Away] {
            if let Some(p) = s.agent_problem(team) {
                return Err(format!("{team:?}: {p}"));
            }
        }
        let [h, a] = s.state().score;
        println!("  {h} : {a}");
        gf += h;
        ga += a;
        match h.cmp(&a) {
            std::cmp::Ordering::Greater => wins += 1,
            std::cmp::Ordering::Equal => draws += 1,
            std::cmp::Ordering::Less => losses += 1,
        }
    }
    println!("Home W/D/L {wins}/{draws}/{losses}, goals {gf}:{ga}");
    Ok(())
}
