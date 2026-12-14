//! What any view gets from the engine each step: camera, live FFT and phosphor as display bytes, and the state
//! (every control, readout, goal). One codec for every link: thread, Web Worker, pipe.
use crate::{ctl, phosphor_u8, to_u8};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, io::{self, Read, Write}};
use twin_core::{Goal, Sim};

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Meta {
    pub controls: BTreeMap<String, f64>,
    pub obs: BTreeMap<String, f64>,
    /// Scenario goals (held s, done) and whether they are a one-at-a-time tutorial.
    pub goals: Vec<(Goal, f64, bool)>,
    pub ordered: bool,
    pub t: f64,
    /// Control changes from this view applied so far: once it has sent no more, `controls` is the truth.
    pub seen: u64,
}

pub struct Frame {
    pub screen: Vec<u8>,
    /// Empty: no live FFT.
    pub fft: Vec<u8>,
    pub phosphor: Vec<u8>,
    pub meta: Meta,
}

impl Frame {
    pub fn of(sim: &Sim, seen: u64) -> Self {
        let b = &sim.bus;
        let px = |k: &str| b.screens.get(k).map(|im| to_u8(im, k == "fft" || ctl(b, "mode") != 0.0)).unwrap_or_default();
        let phosphor = b.screens.get("phosphor").map(|im| phosphor_u8(im, 20e-6, ctl(b, "view.eye"))).unwrap_or_default();
        let meta = Meta { controls: b.controls.clone(), obs: b.obs.clone(), goals: b.goals.clone(), ordered: b.ordered, t: sim.t, seen };
        Self { screen: px("screen"), fft: px("fft"), phosphor, meta }
    }

    /// Length-prefixed parts: meta (TOML), screen, fft, phosphor.
    pub fn write(&self, w: &mut impl Write) -> io::Result<()> {
        let meta = toml::to_string(&self.meta).map_err(io::Error::other)?;
        for p in [meta.as_bytes(), &self.screen, &self.fft, &self.phosphor] {
            w.write_all(&(p.len() as u32).to_le_bytes())?;
            w.write_all(p)?;
        }
        w.flush()
    }

    pub fn read(r: &mut impl Read) -> io::Result<Self> {
        let mut part = || -> io::Result<Vec<u8>> {
            let mut n = [0; 4];
            r.read_exact(&mut n)?;
            let mut v = vec![0; u32::from_le_bytes(n) as usize];
            r.read_exact(&mut v).map(|_| v)
        };
        let meta = toml::from_str(&String::from_utf8(part()?).map_err(io::Error::other)?).map_err(io::Error::other)?;
        Ok(Self { meta, screen: part()?, fft: part()?, phosphor: part()? })
    }
}

#[test]
fn frames_survive_the_wire() {
    let goal: Goal = toml::from_str("key = \"obs.kv\"\ntext = \"Saturate \\\"the\\\" filament\"").unwrap();
    let meta = Meta { controls: [("obj.focus".into(), -6e-8)].into(), obs: [("obs.kv".into(), 2e5), ("obs.x".into(), -3.1e-11)].into(), goals: vec![(goal, 0.5, true)], ordered: true, t: 1.25, seen: 7 };
    let f = Frame { screen: vec![1, 2, 3], fft: vec![], phosphor: vec![9], meta };
    let mut wire = vec![];
    f.write(&mut wire).unwrap();
    let g = Frame::read(&mut &wire[..]).unwrap();
    assert!(g.meta == f.meta && (g.screen, g.fft, g.phosphor) == (f.screen, f.fft, f.phosphor));
}
