//! The headless runner's agent mode: ground truth stays hidden, faults cannot be typed in, EOF ends the run.
use std::{io::Write, process::{Command, Stdio}};

#[test]
fn agent_mode_hides_ground_truth_and_scores_the_run() {
    let dir = std::env::temp_dir().join(format!("tem-agent-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let scn = dir.join("s.toml");
    let goal = "[[goal]]\nkey = \"obs.a1\"\nmax = 2e-9\nhold = 0.2\ntext = \"stigmate\"\n";
    std::fs::write(&scn, format!("scene = \"a-c\"\nn = 64\nsteps = 50\n[[event]]\nt = 0\nkey = \"fault.a1_x\"\nvalue = 5e-8\n{goal}")).unwrap();
    let [s, d] = [&scn, &dir].map(|p| p.to_str().unwrap());
    let io = || Stdio::piped();
    let mut tem = Command::new(env!("CARGO_BIN_EXE_tem")).args([s, d, "-"]).stdin(io()).stdout(io()).stderr(io()).spawn().unwrap();
    tem.stdin.take().unwrap().write_all(b"obj.stig_x -5e-8 fault.a1_x 0\n\n\n\n").unwrap();
    let out = tem.wait_with_output().unwrap();
    let (o, e) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(o.contains("obs.current") && !o.contains("obs.a1"), "{o}");
    assert_eq!(o.lines().count(), 6, "header and five frames, then EOF ends the run");
    assert!(e.contains("PASS\t0.30\tobs.a1 0.0000e0") && e.contains("time\t0.50 s"), "{e}");
}
