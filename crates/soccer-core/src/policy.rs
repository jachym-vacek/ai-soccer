//! Policy inference: a dense MLP forward pass over an exported weight file
//! (`*.policy.bin`, docs/policy-weights.md; ADR-0002). No dependencies, so a
//! future WASM Viewer can reuse it.

use crate::agents::Rng;
use crate::observation::ObservationSpec;
use crate::{Action, MOVEMENT_OPTIONS, Movement};

const MAGIC: &[u8; 4] = b"AISP";
/// Newest weight-file version this reader understands (it reads 1 too).
const VERSION: u32 = 2;
/// Action heads: movement options, then Kick (no / yes).
const HEAD_SIZES: [usize; 2] = [MOVEMENT_OPTIONS, 2];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Activation {
    Relu,
    Tanh,
    Sigmoid,
    Elu,
    Identity,
}

impl Activation {
    fn parse(name: &str) -> Result<Activation, String> {
        Ok(match name {
            "relu" => Activation::Relu,
            "tanh" => Activation::Tanh,
            "sigmoid" => Activation::Sigmoid,
            "elu" => Activation::Elu,
            "identity" => Activation::Identity,
            _ => return Err(format!("unknown activation {name:?}")),
        })
    }

    fn apply(self, x: f32) -> f32 {
        match self {
            Activation::Relu => x.max(0.0),
            Activation::Tanh => x.tanh(),
            Activation::Sigmoid => 1.0 / (1.0 + (-x).exp()),
            Activation::Elu => {
                if x > 0.0 {
                    x
                } else {
                    x.exp_m1()
                }
            }
            Activation::Identity => x,
        }
    }
}

#[derive(Clone, Debug)]
struct Layer {
    inputs: usize,
    outputs: usize,
    activation: Activation,
    /// Row-major `[outputs][inputs]`.
    weight: Vec<f32>,
    bias: Vec<f32>,
}

/// A Policy loaded from a weight file: stacked Observation in, Action logits out.
#[derive(Clone, Debug)]
pub struct Policy {
    obs_len: usize,
    /// The Observation signature it was trained with (version-2 files).
    spec: Option<ObservationSpec>,
    layers: Vec<Layer>,
}

struct Reader<'a> {
    b: &'a [u8],
    off: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], String> {
        let end = self.off.checked_add(n).filter(|&e| e <= self.b.len());
        let end = end.ok_or("policy file is truncated")?;
        let s = &self.b[self.off..end];
        self.off = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<usize, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()) as usize)
    }
    fn f32s(&mut self, n: usize) -> Result<Vec<f32>, String> {
        let bytes = self.take(n.checked_mul(4).ok_or("policy file is truncated")?)?;
        let (chunks, _) = bytes.as_chunks::<4>();
        Ok(chunks.iter().map(|&c| f32::from_le_bytes(c)).collect())
    }
}

impl Policy {
    /// Parse a weight file (docs/policy-weights.md, version 1 or 2).
    pub fn from_bytes(bytes: &[u8]) -> Result<Policy, String> {
        let mut r = Reader { b: bytes, off: 0 };
        if r.take(4).ok() != Some(MAGIC.as_slice()) {
            return Err("not a policy weight file".into());
        }
        let version = r.u32()?;
        if !(1..=VERSION as usize).contains(&version) {
            return Err(format!("unsupported policy file version {version}"));
        }
        let obs_len = r.u32()?;
        let spec = if version >= 2 {
            let len = r.u32()?;
            let text = std::str::from_utf8(r.take(len)?).map_err(|e| e.to_string())?;
            Some(ObservationSpec::from_toml(text)?)
        } else {
            None
        };
        let n_heads = r.u32()?;
        let heads = (0..n_heads)
            .map(|_| r.u32())
            .collect::<Result<Vec<_>, _>>()?;
        if heads != HEAD_SIZES {
            return Err(format!(
                "expected Action heads {HEAD_SIZES:?}, got {heads:?}"
            ));
        }
        let n_layers = r.u32()?;
        let mut layers = Vec::with_capacity(n_layers.min(64));
        let mut prev = obs_len;
        for k in 0..n_layers {
            let inputs = r.u32()?;
            let outputs = r.u32()?;
            let act_len = r.take(1)?[0] as usize;
            let name = std::str::from_utf8(r.take(act_len)?).map_err(|e| e.to_string())?;
            let activation = Activation::parse(name)?;
            if inputs != prev {
                return Err(format!("layer {k} takes {inputs} inputs, expected {prev}"));
            }
            let weight = r.f32s(inputs.checked_mul(outputs).ok_or("layer too large")?)?;
            let bias = r.f32s(outputs)?;
            layers.push(Layer {
                inputs,
                outputs,
                activation,
                weight,
                bias,
            });
            prev = outputs;
        }
        if r.off != bytes.len() {
            return Err("trailing bytes in policy file".into());
        }
        let logits: usize = HEAD_SIZES.iter().sum();
        if layers.is_empty() || prev != logits {
            return Err(format!("policy must output {logits} logits, got {prev}"));
        }
        Ok(Policy {
            obs_len,
            spec,
            layers,
        })
    }

    pub fn load(path: impl AsRef<std::path::Path>) -> Result<Policy, String> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Policy::from_bytes(&bytes).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Length of the stacked Observation this Policy expects.
    /// The Observation signature the Policy was trained with, if its file
    /// records it (version 2 and later).
    pub fn observation_spec(&self) -> Option<&ObservationSpec> {
        self.spec.as_ref()
    }

    pub fn obs_len(&self) -> usize {
        self.obs_len
    }

    /// The 11 Action logits: 9 movement options, then Kick no / yes.
    pub fn logits(&self, obs: &[f32]) -> Vec<f32> {
        assert_eq!(obs.len(), self.obs_len, "Observation length");
        let mut x = obs.to_vec();
        for l in &self.layers {
            x = (0..l.outputs)
                .map(|o| {
                    let row = &l.weight[o * l.inputs..(o + 1) * l.inputs];
                    let y = l.bias[o] + row.iter().zip(&x).map(|(w, v)| w * v).sum::<f32>();
                    l.activation.apply(y)
                })
                .collect();
        }
        x
    }

    /// The most likely Action (deterministic play), in the Player's mirrored frame.
    pub fn greedy_action(&self, obs: &[f32]) -> Action {
        let z = self.logits(obs);
        let (mv, kick) = z.split_at(MOVEMENT_OPTIONS);
        to_action(argmax(mv), argmax(kick))
    }

    /// An Action sampled from the softmax of each head (how the Policy is
    /// trained and evaluated), in the Player's mirrored frame.
    pub fn sample_action(&self, obs: &[f32], rng: &mut Rng) -> Action {
        let z = self.logits(obs);
        let (mv, kick) = z.split_at(MOVEMENT_OPTIONS);
        let m = sample(mv, rng);
        let k = sample(kick, rng);
        to_action(m, k)
    }
}

fn to_action(movement: usize, kick: usize) -> Action {
    Action {
        movement: Movement::from_index(movement).unwrap(),
        kick: kick == 1,
    }
}

fn argmax(z: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in z.iter().enumerate() {
        if v > z[best] {
            best = i;
        }
    }
    best
}

fn sample(z: &[f32], rng: &mut Rng) -> usize {
    let max = z.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let p: Vec<f64> = z.iter().map(|&v| ((v - max) as f64).exp()).collect();
    let u = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64 * p.iter().sum::<f64>();
    let mut acc = 0.0;
    for (i, &pi) in p.iter().enumerate() {
        acc += pi;
        if u < acc {
            return i;
        }
    }
    p.len() - 1
}
