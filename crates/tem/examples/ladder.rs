//! The physics ladder (see tem::ladder): `cargo run --release -p tem --example ladder [filter]`.
use std::{fs, io::Write, process::Command};
fn main() {
    let filter = std::env::args().nth(1).unwrap_or_default();
    let git = |a: &[&str]| Command::new("git").args(a).output().ok().map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string());
    let dirty = git(&["status", "--porcelain", "crates"]).is_some_and(|s| !s.is_empty());
    let rev = git(&["rev-parse", "--short", "HEAD"]).unwrap_or_default() + if dirty { "+" } else { "" };
    let backend = tem::ladder::backend();
    let pts = tem::ladder::run(&filter);
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../validation");
    let path = format!("{dir}/ladder.tsv");
    let new = !fs::metadata(&path).is_ok();
    let mut f = fs::OpenOptions::new().create(true).append(true).open(&path).unwrap();
    if new {
        writeln!(f, "rev\tbackend\ttier\ttask\tknob\tvalue\treference\terr\tsecs\tok").unwrap();
    }
    for p in &pts {
        writeln!(f, "{rev}\t{backend}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}", p.tier, p.task, p.knob, p.value, p.reference, p.err, p.secs, p.ok).unwrap();
    }
    let rows: Vec<_> = fs::read_to_string(&path).unwrap().lines().skip(1).map(|l| {
        let c: Vec<&str> = l.split('\t').collect();
        (format!("{} {}", c[0], c[1]), c[3].to_string(), c[8].parse().unwrap(), c[7].parse().unwrap(), c[9] == "true")
    }).collect();
    fs::write(format!("{dir}/ladder.svg"), tem::ladder::svg(&rows)).unwrap();
    // A task fails if its finest fidelity misses.
    let miss: Vec<_> = pts.iter().enumerate().filter(|(i, p)| !p.ok && pts.get(i + 1).is_none_or(|q| q.task != p.task)).map(|(_, p)| p.task).collect();
    if !miss.is_empty() {
        eprintln!("missed: {miss:?}");
        std::process::exit(1);
    }
}
