//! The Observation signature: what a Policy's input numbers mean.

use soccer_core::observation::ObservationSpec;
use soccer_core::{Config, RayShape};

#[test]
fn a_spec_round_trips_through_its_text() {
    let spec = ObservationSpec::of(&Config::preset(1));
    let text = spec.to_toml();
    assert!(text.contains("ray_shape = \"line\""), "{text}");
    assert_eq!(ObservationSpec::from_toml(&text).unwrap(), spec);
    assert!(ObservationSpec::from_toml("not toml [").is_err());
}

#[test]
fn line_and_sector_rays_differ_even_though_the_length_is_the_same() {
    let line = Config::preset(1);
    let mut sector = line.clone();
    sector.sensors.ray_shape = RayShape::Sector;
    let why = ObservationSpec::of(&line)
        .mismatch(&ObservationSpec::of(&sector))
        .expect("a mismatch");
    assert!(
        why.contains("ray_shape") && why.contains("line") && why.contains("sector"),
        "{why}"
    );
}

#[test]
fn every_difference_is_named() {
    let a = Config::preset(1);
    let mut b = a.clone();
    b.sensors.occlusion = false;
    b.sensors.ray_max_range = 12.0;
    b.physics.player_max_speed = 3.0;
    let why = ObservationSpec::of(&a)
        .mismatch(&ObservationSpec::of(&b))
        .unwrap();
    for field in ["occlusion", "ray_max_range", "player_max_speed"] {
        assert!(why.contains(field), "{field} in {why}");
    }
}

#[test]
fn team_size_pitch_and_rewards_are_not_part_of_the_observation() {
    let one = Config::preset(1);
    let mut three = one.with_team_size(3);
    three.rewards.goal = 5.0;
    three.physics.kick_impulse = 9.0;
    assert_eq!(
        ObservationSpec::of(&one).mismatch(&ObservationSpec::of(&three)),
        None
    );
}
