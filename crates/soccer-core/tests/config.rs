use soccer_core::Config;

#[test]
fn empty_toml_gives_the_1v1_preset() {
    let c = Config::from_toml_str("").unwrap();
    assert_eq!(c, Config::preset(1));
    assert_eq!(c.rules.team_size, 1);
    assert_eq!(c.sensors.rays, 32);
    assert_eq!(c.sensors.frame_stack, 3);
    assert!(c.sensors.occlusion);
    assert_eq!(c.rules.decision_interval_ticks, 4);
    assert_eq!(c.rules.match_seconds, 60.0);
}

#[test]
fn larger_team_size_preset_has_a_larger_pitch() {
    let small = Config::preset(1);
    let big = Config::preset(3);
    assert!(big.physics.pitch_width > small.physics.pitch_width);
    assert!(big.physics.pitch_height > small.physics.pitch_height);
}

#[test]
fn pitch_keeps_growing_up_to_5v5_and_stays_at_the_5v5_layout_beyond() {
    let p: Vec<Config> = (1..=6).map(Config::preset).collect();
    for w in p[..5].windows(2) {
        assert!(w[1].physics.pitch_width > w[0].physics.pitch_width);
        assert!(w[1].physics.pitch_height > w[0].physics.pitch_height);
        assert!(w[1].physics.goal_width > w[0].physics.goal_width);
    }
    let four = &p[3].physics;
    assert_eq!((four.pitch_width, four.pitch_height, four.goal_width), (46.0, 30.0, 8.0));
    let five = &p[4];
    assert_eq!(
        (five.physics.pitch_width, five.physics.pitch_height, five.physics.goal_width),
        (52.0, 34.0, 9.0)
    );
    assert_eq!((five.rules.kickoff_distance, five.rules.kickoff_spread_degrees), (8.0, 140.0));
    assert_eq!(p[5].physics, p[4].physics);
    assert_eq!(p[5].rules.kickoff_distance, p[4].rules.kickoff_distance);
}

#[test]
fn toml_overrides_only_the_given_fields_on_top_of_the_team_size_preset() {
    let c = Config::from_toml_str(
        r#"
        [rules]
        team_size = 3
        match_seconds = 30.0

        [physics]
        kick_impulse = 9.0

        [sensors]
        occlusion = false

        [rewards]
        kick = 0.5
        "#,
    )
    .unwrap();
    let preset = Config::preset(3);
    assert_eq!(c.rules.team_size, 3);
    assert_eq!(c.rules.match_seconds, 30.0);
    assert_eq!(c.physics.kick_impulse, 9.0);
    assert!(!c.sensors.occlusion);
    assert_eq!(c.rewards.kick, 0.5);
    assert_eq!(c.physics.pitch_width, preset.physics.pitch_width);
    assert_eq!(c.rewards.goal, preset.rewards.goal);
}

#[test]
fn unknown_keys_are_rejected_so_typos_do_not_pass_silently() {
    assert!(Config::from_toml_str("[physics]\nkick_impuls = 3.0").is_err());
    assert!(Config::from_toml_str("[nonsense]\nx = 1").is_err());
}

#[test]
fn rule_switches_section_exists_and_rejects_unknown_switches() {
    assert!(Config::from_toml_str("[rules.switches]\n").is_ok());
    assert!(Config::from_toml_str("[rules.switches]\noffside = true").is_err());
}

#[test]
fn a_runs_frozen_experiment_config_yields_its_simulation_sections() {
    let run = "[sensors]\nrays = 16\nframe_stack = 2\n\n[network]\nhidden = [64]\n\
               [training]\nseed = 3\n[selfplay]\nelo_k = 16.0\n";
    let c = Config::from_experiment_toml_str(run).unwrap();
    assert_eq!(c.sensors.rays, 16);
    assert_eq!(c.sensors.frame_stack, 2);
    assert_eq!(c.physics, Config::preset(1).physics);
    // Typos inside the simulation sections are still errors. (Unknown
    // sections are the Python side's to reject, before a Run starts.)
    assert!(Config::from_experiment_toml_str("[sensors]\nrayz = 3").is_err());
}

#[test]
fn a_run_config_keeps_only_the_simulation_sections_whatever_else_it_holds() {
    let run = "[sensors]\nrays = 8\n[network]\nhidden = [4]\n[eval]\nanything = 1\n[future_python_section]\nx = \"y\"\n";
    let c = Config::from_experiment_toml_str(run).unwrap();
    assert_eq!(c.sensors.rays, 8);
}

#[test]
fn sim_sections_are_exactly_the_sections_of_a_config() {
    let table = toml::Table::try_from(Config::preset(1)).unwrap();
    let mut keys: Vec<&str> = table.keys().map(String::as_str).collect();
    let mut sections = soccer_core::SIM_SECTIONS.to_vec();
    keys.sort();
    sections.sort();
    assert_eq!(keys, sections);
}
