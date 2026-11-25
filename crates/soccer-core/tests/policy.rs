//! Rust Policy inference (ADR-0002, docs/policy-weights.md).
//!
//! The parity fixture is written by `python/scripts/make_parity_fixture.py`
//! from PyTorch; `python/tests/test_parity_fixture.py` checks its logits are
//! PyTorch's.

use soccer_core::policy::Policy;

const FIXTURE_BIN: &[u8] = include_bytes!("fixtures/parity.policy.bin");
const FIXTURE_JSON: &str = include_str!("fixtures/parity.json");
const FIXTURE_V1: &[u8] = include_bytes!("fixtures/parity_v1.policy.bin");

#[derive(serde::Deserialize)]
struct Fixture {
    obs_len: usize,
    inputs: Vec<Vec<f32>>,
    logits: Vec<Vec<f32>>,
}

#[test]
fn logits_match_pytorch_on_exported_weights() {
    let fx: Fixture = serde_json::from_str(FIXTURE_JSON).unwrap();
    let policy = Policy::from_bytes(FIXTURE_BIN).unwrap();
    assert_eq!(policy.obs_len(), fx.obs_len);
    for (x, expected) in fx.inputs.iter().zip(&fx.logits) {
        let got = policy.logits(x);
        assert_eq!(got.len(), 11);
        for (g, e) in got.iter().zip(expected) {
            assert!(
                (g - e).abs() <= 1e-5 + 1e-5 * e.abs(),
                "logits differ: rust {got:?}\ntorch {expected:?}"
            );
        }
    }
}

#[test]
fn greedy_action_takes_the_argmax_of_each_head() {
    // Hand-built file: obs_len 2, one identity layer 2 -> 11 whose weights copy
    // x[0] onto movement logit 3 (N) and x[1] onto Kick logit 1.
    let mut w = vec![0.0f32; 11 * 2];
    w[3 * 2] = 1.0;
    w[10 * 2 + 1] = 1.0;
    let policy =
        Policy::from_bytes(&policy_file(2, &[(2, 11, "identity", &w, &[0.0; 11])])).unwrap();
    let a = policy.greedy_action(&[1.0, 1.0]);
    assert_eq!(a.movement, soccer_core::Movement::N);
    assert!(a.kick);
    let a = policy.greedy_action(&[1.0, -1.0]);
    assert!(!a.kick);
}

#[test]
fn sampled_actions_follow_the_softmax() {
    // Movement logits: only E (index 1) is likely; Kick is 50/50.
    let mut b = [-30.0f32; 11];
    b[1] = 0.0;
    b[9] = 0.0;
    b[10] = 0.0;
    let policy =
        Policy::from_bytes(&policy_file(1, &[(1, 11, "identity", &[0.0; 11], &b)])).unwrap();
    let mut rng = soccer_core::agents::Rng::new(3);
    let mut kicks = 0;
    for _ in 0..2000 {
        let a = policy.sample_action(&[0.0], &mut rng);
        assert_eq!(a.movement, soccer_core::Movement::E);
        kicks += a.kick as u32;
    }
    assert!((900..1100).contains(&kicks), "kicks = {kicks}");
}

#[test]
fn malformed_files_are_rejected_with_an_error() {
    assert!(Policy::from_bytes(b"NOPE").is_err());
    let mut trailing = FIXTURE_BIN.to_vec();
    trailing.push(0);
    assert!(Policy::from_bytes(&trailing).is_err());
    assert!(Policy::from_bytes(&FIXTURE_BIN[..FIXTURE_BIN.len() - 4]).is_err());
    let bad_act = policy_file(1, &[(1, 11, "gelu", &[0.0; 11], &[0.0; 11])]);
    assert!(Policy::from_bytes(&bad_act).is_err());
    let wrong_out = policy_file(1, &[(1, 10, "identity", &[0.0; 10], &[0.0; 10])]);
    assert!(Policy::from_bytes(&wrong_out).is_err());
}

/// A weight file in the documented format (version 1, heads 9 + 2).
/// (in, out, activation, weight, bias)
type LayerSpec<'a> = (u32, u32, &'a str, &'a [f32], &'a [f32]);

fn policy_file(obs_len: u32, layers: &[LayerSpec]) -> Vec<u8> {
    let mut b = b"AISP".to_vec();
    for v in [1u32, obs_len, 2, 9, 2, layers.len() as u32] {
        b.extend(v.to_le_bytes());
    }
    for &(i, o, act, w, bias) in layers {
        b.extend(i.to_le_bytes());
        b.extend(o.to_le_bytes());
        b.push(act.len() as u8);
        b.extend(act.as_bytes());
        for x in w.iter().chain(bias) {
            b.extend(x.to_le_bytes());
        }
    }
    b
}

#[test]
fn a_version_2_file_carries_the_observation_spec_it_was_trained_with() {
    use soccer_core::observation::ObservationSpec;
    let p = Policy::from_bytes(FIXTURE_BIN).unwrap();
    assert_eq!(
        p.observation_spec(),
        Some(&ObservationSpec::of(&soccer_core::Config::preset(1)))
    );
}

#[test]
fn a_version_1_file_still_loads_without_a_spec_and_gives_the_same_logits() {
    let old = Policy::from_bytes(FIXTURE_V1).unwrap();
    let new = Policy::from_bytes(FIXTURE_BIN).unwrap();
    assert_eq!(old.observation_spec(), None);
    let x = vec![0.3; old.obs_len()];
    assert_eq!(old.logits(&x), new.logits(&x));
}
