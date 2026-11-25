//! Python module `soccer_core`: the batched simulation as a vectorised env.
//!
//! Output arrays are allocated once and owned by Python; every `reset`/`step`
//! writes into them in place (zero-copy) and returns the same arrays, so
//! copy them if you need to keep a previous step's values.

use numpy::{PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray3};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use sim::observation::{ObservationSpec, RayKind, frame_len};
use sim::{Action, Config, MOVEMENT_OPTIONS, SIM_SECTIONS, TICKS_PER_SECOND};

#[pyclass(module = "soccer_core")]
struct BatchEnv {
    inner: sim::BatchEnv,
    config: Config,
    obs: Py<PyArray3<f32>>,
    rew: Py<PyArray2<f32>>,
    done: Py<PyArray1<bool>>,
    goals: Py<PyArray2<u32>>,
    scratch: Vec<Action>,
}

type StepOut<'py> = (
    Bound<'py, PyArray3<f32>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray1<bool>>,
    Bound<'py, PyArray2<u32>>,
);

#[pymethods]
impl BatchEnv {
    /// `config`: TOML text; `config_path`: path to a TOML file (not both).
    /// Missing fields come from the preset for `rules.team_size`.
    #[new]
    #[pyo3(signature = (n_matches, config=None, config_path=None, seed=0))]
    fn new(
        py: Python<'_>,
        n_matches: usize,
        config: Option<&str>,
        config_path: Option<std::path::PathBuf>,
        seed: u64,
    ) -> PyResult<Self> {
        let config = match (config, config_path) {
            (Some(_), Some(_)) => {
                return Err(PyValueError::new_err(
                    "pass config or config_path, not both",
                ));
            }
            (Some(s), None) => Config::from_toml_str(s),
            (None, Some(p)) => Config::from_toml_file(p),
            (None, None) => Config::from_toml_str(""),
        }
        .map_err(PyValueError::new_err)?;
        if n_matches == 0 {
            return Err(PyValueError::new_err("n_matches must be >= 1"));
        }
        let inner = sim::BatchEnv::new(&config, n_matches, seed);
        let (p, ol) = (inner.players_per_match(), inner.observation_len());
        Ok(BatchEnv {
            obs: PyArray3::zeros(py, [n_matches, p, ol], false).unbind(),
            rew: PyArray2::zeros(py, [n_matches, p], false).unbind(),
            done: PyArray1::from_vec(py, vec![false; n_matches]).unbind(),
            goals: PyArray2::zeros(py, [n_matches, 2], false).unbind(),
            scratch: vec![Action::IDLE; n_matches * p],
            inner,
            config,
        })
    }

    #[getter]
    fn n_matches(&self) -> usize {
        self.inner.n_matches()
    }
    #[getter]
    fn players_per_match(&self) -> usize {
        self.inner.players_per_match()
    }
    #[getter]
    fn team_size(&self) -> usize {
        self.config.players_per_team()
    }
    /// Length of one stacked Observation.
    #[getter]
    fn observation_len(&self) -> usize {
        self.inner.observation_len()
    }
    /// Length of one Observation frame (`observation_len / frame_stack`).
    #[getter]
    fn frame_len(&self) -> usize {
        frame_len(&self.config)
    }
    /// Decision Steps in one full Match (the last may be cut short).
    #[getter]
    fn decision_steps_per_match(&self) -> u32 {
        self.config.decision_steps_per_match()
    }
    /// The fully resolved config as TOML.
    #[getter]
    fn config_toml(&self) -> String {
        self.config.to_toml_string()
    }

    /// Restart every Match at Kickoff; returns Observations `[n, players, obs_len]`.
    fn reset<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f32>>> {
        let obs = self.obs.bind(py).clone();
        {
            let mut ow = obs.readwrite();
            let o = ow
                .as_slice_mut()
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            let inner = &mut self.inner;
            py.detach(|| inner.reset(o));
        }
        Ok(obs)
    }

    /// Step one Decision Step. `actions`: int64 `[n, players, 2]` of
    /// (movement 0..9, kick 0/1) in each Player's mirrored frame.
    /// Returns (observations, rewards `[n, players]`, dones `[n]`, goals
    /// uint32 `[n, 2]`): the Goals (Home, Away) scored during this Decision
    /// Step, including those of a Match that ended on it.
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArray3<'py, i64>,
    ) -> PyResult<StepOut<'py>> {
        let a = actions
            .as_slice()
            .map_err(|_| PyValueError::new_err("actions must be C-contiguous"))?;
        let (obs, rew, done, goals) = (
            self.obs.bind(py).clone(),
            self.rew.bind(py).clone(),
            self.done.bind(py).clone(),
            self.goals.bind(py).clone(),
        );
        {
            let (mut ow, mut rw, mut dw, mut gw) = (
                obs.readwrite(),
                rew.readwrite(),
                done.readwrite(),
                goals.readwrite(),
            );
            let err = |e: numpy::AsSliceError| PyRuntimeError::new_err(e.to_string());
            let (o, r, d, g) = (
                ow.as_slice_mut().map_err(err)?,
                rw.as_slice_mut().map_err(err)?,
                dw.as_slice_mut().map_err(err)?,
                gw.as_slice_mut().map_err(err)?,
            );
            let inner = &mut self.inner;
            py.detach(|| inner.step_indices(a, o, r, d, g))
                .map_err(PyValueError::new_err)?;
        }
        Ok((obs, rew, done, goals))
    }

    /// Random Agent Actions for every Player, int64 `[n, players, 2]`.
    fn random_actions<'py>(&mut self, py: Python<'py>) -> Bound<'py, PyArray3<i64>> {
        let mut scratch = std::mem::take(&mut self.scratch);
        self.inner.random_actions(&mut scratch);
        let out = self.encode(py, &scratch);
        self.scratch = scratch;
        out
    }

    /// Scripted Bot Actions for every Player, int64 `[n, players, 2]`.
    fn scripted_bot_actions<'py>(&mut self, py: Python<'py>) -> Bound<'py, PyArray3<i64>> {
        let mut scratch = std::mem::take(&mut self.scratch);
        self.inner.scripted_bot_actions(&mut scratch);
        let out = self.encode(py, &scratch);
        self.scratch = scratch;
        out
    }

    /// Multiply every Shaping Reward weight by `scale` (for annealing).
    fn set_shaping_scale(&mut self, scale: f32) {
        self.inner.set_shaping_scale(scale);
    }

    /// Current Score of each Match, uint32 `[n, 2]` (Home, Away).
    fn scores<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<u32>> {
        let flat: Vec<u32> = self
            .inner
            .envs()
            .iter()
            .flat_map(|e| e.state().score)
            .collect();
        PyArray1::from_vec(py, flat)
            .reshape([self.inner.n_matches(), 2])
            .expect("shape matches")
    }
}

impl BatchEnv {
    fn encode<'py>(&self, py: Python<'py>, actions: &[Action]) -> Bound<'py, PyArray3<i64>> {
        let flat: Vec<i64> = actions
            .iter()
            .flat_map(|a| [a.movement as i64, a.kick as i64])
            .collect();
        PyArray1::from_vec(py, flat)
            .reshape([self.inner.n_matches(), self.inner.players_per_match(), 2])
            .expect("shape matches")
    }
}

/// The Observation spec (canonical TOML text) of a simulation config given
/// as TOML text: what the numbers of its Observations mean.
#[pyfunction]
fn observation_spec(config: &str) -> PyResult<String> {
    let c = Config::from_toml_str(config).map_err(PyValueError::new_err)?;
    Ok(ObservationSpec::of(&c).to_toml())
}

/// `None` if Observations under spec `now` mean the same as under `trained`;
/// otherwise what differs.
#[pyfunction]
fn observation_spec_mismatch(trained: &str, now: &str) -> PyResult<Option<String>> {
    let parse = |s: &str| ObservationSpec::from_toml(s).map_err(PyValueError::new_err);
    Ok(parse(trained)?.mismatch(&parse(now)?))
}

#[pymodule]
fn soccer_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<BatchEnv>()?;
    m.add_function(wrap_pyfunction!(observation_spec, m)?)?;
    m.add_function(wrap_pyfunction!(observation_spec_mismatch, m)?)?;
    m.add("MOVEMENT_OPTIONS", MOVEMENT_OPTIONS)?;
    m.add("TICKS_PER_SECOND", TICKS_PER_SECOND)?;
    m.add("SIM_SECTIONS", SIM_SECTIONS)?;
    let kinds: Vec<&str> = RayKind::ALL.iter().map(|k| k.name()).collect();
    m.add("RAY_KINDS", kinds)?;
    Ok(())
}
