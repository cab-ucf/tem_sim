import sys
import time

import numpy as np
import temtwin


def test_knock_on_threshold_and_scale():
    assert temtwin.knock_on(80e3)[0] == 0.0
    s300 = temtwin.knock_on(300e3)[0]
    assert 5e-28 < s300 < 2e-27  # ~11 barn for a wall facing the beam


def test_drive_read_and_ground_truth():
    s = temtwin.Sim(scene="cnt-mix", n=64, seed=5)
    assert "cnt-mix" in s.scenes()
    tubes = s.tubes(-2e-6, -2e-6, 2e-6, 2e-6)
    assert tubes and all(t["outer"] >= t["inner"] > 0 for t in tubes)
    s.update({"mag": 5e4, "screen.up": 1})
    s.step(0.1, 2)
    assert s.get("mag") == 5e4 and abs(s.t - 0.2) < 1e-9
    im = s.image("screen")
    assert im.shape == (64, 64) and im.dtype == np.float32 and im.mean() > 0
    console, obs = s.console(), s.obs()
    assert set(console) <= set(obs) and "obs.a1" in obs and "obs.a1" not in console


def test_unknown_controls_are_key_errors_with_the_closest_names():
    scope, truth = temtwin.open("a-c", n=32)
    for bad in (lambda: scope.set("obj.focuss", -1e-6), lambda: scope.get("magnification"), lambda: scope.set("fault.a1_x", 1e-8)):
        try:
            bad()
            raise AssertionError("accepted")
        except KeyError:
            pass
    try:
        scope.set("obj.focuss", -1e-6)
    except KeyError as e:
        assert "obj.focus" in str(e)
    assert temtwin.CONTROLS["obj.focus"][0] == "m" and temtwin.CONTROLS["ht"][1] == 200e3
    truth.fault("fault.a1_x", 1e-8)


def test_a_frame_is_exposed_after_the_settings_it_reports():
    scope, _ = temtwin.open("a-c", n=64, exposure=0.5)
    scope.acquire(0.5)
    scope.wait(0.3)
    scope.set("obj.focus", -1e-6)
    changed = scope.t
    f = scope.acquire()
    assert f.t - f.exposure >= changed - 1e-9 and f.controls["obj.focus"] == -1e-6
    assert np.asarray(f).shape == (64, 64) and f.dx > 0 and f.console["obs.defocus"] < 0


def test_a_control_reads_back_at_once_and_a_long_exposure_is_waited_for():
    scope, _ = temtwin.open("a-c", n=32)
    scope.set("mag", 3e5)
    assert scope.get("mag") == 3e5
    f = scope.acquire(2.0)
    assert f.exposure == 2.0 and f.controls["exposure"] == 2.0 and abs(scope.t - f.t) < 1e-9


def test_the_stage_travels_and_the_beam_exposes_the_track():
    # Beam on, a 40 um move at the goniometer's 100 um/s: it takes instrument time, the track is exposed, a point
    # beside it is not; looked at afterwards with the beam blanked.
    scope, truth = temtwin.open("a-c", n=32, mag=2000.0)
    scope.wait(0.2)
    r = scope.console()["obs.radius"]
    t0 = scope.t
    scope.move_to(40e-6, 0.0)
    assert scope.t - t0 >= 0.4
    scope.set("beam.blank", 1)
    on = scope.move_to(20e-6, 0.0)["obs.dose_here"]
    off = scope.move_to(20e-6, 3 * r + 5e-6)["obs.dose_here"]
    assert on > 0 and off == 0, (on, off)


def test_an_exchange_pumps_the_column_down_before_the_valves_open():
    film = 'name = "film-5nm"\n[[part]]\nbox = [[-3000, -3000, 0], [3000, 3000, 5]]\namorphous = [[6, 100]]\n'
    scope, truth = temtwin.open("a-c", n=32, samples=[film])
    assert "film-5nm" in scope.specimens() and "film-5nm" not in temtwin.Sim(scene="a-c", n=32).scenes()
    t0 = scope.t
    c = scope.exchange("film-5nm")
    assert scope.t - t0 >= 170 and c["obs.vacuum_ok"] == 1 and c["obs.vacuum"] < 1e-4
    assert c["obs.specimen"] == scope.specimens().index("film-5nm")
    assert "obs.view_x" in truth.obs() and "obs.view_x" not in c and not hasattr(scope, "tubes")


def test_the_console_shows_this_simulation_and_its_knobs_drive_it(tmp_path, monkeypatch):
    # A stand-in console (`tem-view --attach` speaks the same): reads the first frame (length-prefixed meta TOML,
    # then images), doubles MAG, keeps reading.
    console = tmp_path / "console"
    console.write_text(f"""#!{sys.executable}
import struct, sys, tomllib
part = lambda: sys.stdin.buffer.read(struct.unpack("<I", sys.stdin.buffer.read(4))[0])
print("mag", 2 * tomllib.loads(part().decode())["controls"]["mag"], flush=True)
while sys.stdin.buffer.read(1 << 16):
    pass
""")
    console.chmod(0o755)
    monkeypatch.setenv("TEM_VIEWER", str(console))
    scope, _ = temtwin.open("a-c", n=32)
    scope.show()
    for _ in range(100):
        scope.wait(0.1)
        if scope.get("mag") != 5e4:
            break
        time.sleep(0.01)
    assert scope.get("mag") == 1e5
    scope.set("lowdose", 1)  # low dose is the instrument's, not the console's
    scope.wait(0.1)
    assert scope.get("mag") == 2000
