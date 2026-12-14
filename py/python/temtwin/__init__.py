"""The TEM twin from Python.

`open` gives the microscope as its operator has it (`Instrument`) and, apart, what only the experimenter knows
(`Truth`). Nothing jumps: every action takes the instrument time it takes on the machine. The stage travels, and
the beam exposes whatever it crosses on the way, so the specimen depends on the path taken. An exchange waits for
the column to pump down. A frame is exposed after the settings it reports. The simulation runs as fast as it
computes; `t` is the time that has passed on the instrument. `Sim` is the low-level twin both are built on.
"""
from dataclasses import dataclass

import numpy as np

from ._core import CONSOLE, CONTROLS, FAULTS, Sim, add_sample, knock_on

__all__ = ["open", "Instrument", "Truth", "Frame", "Sim", "add_sample", "knock_on", "CONSOLE", "CONTROLS", "FAULTS"]


@dataclass
class Frame:
    """A camera frame: electrons per pixel, exposed from `t - exposure` to `t` (instrument s) under `controls`.
    `console` holds the readouts at readout: pixel size (`obs.dx`), dose, stage position and so on."""
    data: np.ndarray
    t: float
    exposure: float
    controls: dict
    console: dict

    @property
    def dx(self):
        return self.console["obs.dx"]

    def __array__(self, dtype=None, copy=None):
        return self.data if dtype is None else self.data.astype(dtype)


class Instrument:
    """The microscope as its operator has it: controls (`CONTROLS`: SI units, defaults, meaning), the console's
    readouts and the camera."""

    def __init__(self, sim):
        self._sim, self._since = sim, sim.t

    @property
    def t(self):
        """Instrument time (s)."""
        return self._sim.t

    def set(self, key, value=None):
        """Turn a control, `set("mag", 5e4)`, or several, `set({"mag": 5e4, "obj.focus": -5e-7})`. Unknown names
        raise KeyError. The change acts from the next instant."""
        values = key if isinstance(key, dict) else {key: value}
        if any(k.startswith("fault.") for k in values):
            raise KeyError("faults are the experimenter's: Truth.fault")
        self._sim.update(values)
        self._since = self.t

    def get(self, key):
        if key.startswith("fault."):
            raise KeyError("faults are the experimenter's: Truth.fault")
        return self._sim.get(key)

    def console(self):
        """The console's readouts (`CONSOLE`)."""
        return self._sim.console()

    def specimens(self):
        """The specimens the exchange can load, by index."""
        return self._sim.scenes()

    def wait(self, seconds, dt=0.5):
        """Let `seconds` of instrument time pass."""
        steps = max(1, round(seconds / dt))
        self._sim.step(seconds / steps, steps)

    def wait_until(self, done, timeout=600.0, dt=0.5):
        """Step until `done(console)` holds; returns that console. TimeoutError after `timeout` s."""
        end = self.t + timeout
        while not done(c := self.console()):
            if self.t >= end:
                raise TimeoutError(f"still waiting after {timeout} s of instrument time")
            self._sim.step(dt)
        return c

    def move_to(self, x, y, dt=0.5, timeout=600.0):
        """Drive the stage to (x, y) m; returns the console once it stops. It travels at the goniometer's speed,
        and the beam, unless blanked, exposes what it crosses. The readout stops within the play of the target."""
        self.set({"stage.x": x, "stage.y": y})
        self._sim.step(dt)
        c = self.wait_until(lambda c: not c["obs.stage_moving"], timeout, dt)
        self._since = self.t
        return c

    def exchange(self, specimen, dt=5.0, timeout=3600.0):
        """Swap in `specimen` (name or index) through the airlock; returns once the column has pumped down and the
        valves are open. That is minutes of instrument time, with no beam meanwhile."""
        i = specimen if isinstance(specimen, int) else self.specimens().index(specimen)
        if self.console()["obs.specimen"] != i:
            self.set("specimen", i)
            self._sim.step(dt)
            self.wait_until(lambda c: c["obs.vacuum_ok"] and c["obs.specimen"] == i, timeout, dt)
            self._since = self.t
        return self.console()

    def show(self):
        """Watch, and work, this microscope in the 3D console (`Sim.show`)."""
        self._sim.show()

    def live(self, seconds=float("inf")):
        """Real time while the console is open: the 3D game on this microscope (`Sim.live`)."""
        self._sim.live(seconds)

    def acquire(self, exposure=None):
        """The next frame exposed entirely after the last change. The camera reads out continuously, so this
        costs up to two exposures of instrument time. It lifts the screen if the camera needs it."""
        if exposure is not None and exposure != self.get("exposure"):
            self.set("exposure", exposure)
        if not self.get("screen.up") and not (self.get("stem") and not self.get("mode")):
            self.set("screen.up", 1)
        e, last = self.get("exposure"), self.console().get("obs.camera_time", -np.inf)
        for _ in range(8):
            self._sim.step(e)
            c = self.console()
            t = c.get("obs.camera_time", -np.inf)
            if t > last and t - e >= self._since - 1e-9:
                return Frame(self._sim.image("screen"), t, e, {k: self._sim.get(k) for k in CONTROLS}, c)
            last = max(last, t)
        raise RuntimeError("the camera delivers no frames (rendering pending?)")


class Truth:
    """What only the experimenter knows: every readout (where the view really is, drift, ...), the specimen's
    atoms and nanotubes, and the faults to inject."""

    def __init__(self, sim):
        self._sim = sim

    def obs(self):
        """Every readout, ground truth included."""
        return self._sim.obs()

    def atoms(self):
        """Projected atom density in the current view (m^-2)."""
        return self._sim.image("truth")

    def tubes(self, x0, y0, x1, y1, specimen=None):
        """Nanotubes meeting the specimen-plane rectangle (m); see `Sim.tubes`."""
        return self._sim.tubes(x0, y0, x1, y1, specimen)

    def fault(self, key, value):
        """Inject a fault (`FAULTS`, SI)."""
        if key not in FAULTS:
            raise KeyError(f"unknown fault {key!r}; have {FAULTS}")
        self._sim.set(key, value)


def open(scene="au-np", *, samples=(), seed=0, n=256, **keys):
    """A microscope and its ground truth: `scene` loaded, `samples` (sample-file TOML texts) in this microscope's
    library, other scenario keys (`exchange`, `stage_speed`, `oversample`, ...) as given."""
    sim = Sim(scene=scene, seed=seed, n=n, samples=list(samples), **keys)
    sim.step(1e-3)  # the console is live
    return Instrument(sim), Truth(sim)
