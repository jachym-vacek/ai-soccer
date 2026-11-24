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
