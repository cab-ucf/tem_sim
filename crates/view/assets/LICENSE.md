The anatomical arm mesh and skin weights are derived from MakeHuman's CC0 hm08
base mesh and default rig, copyright at release (2020): Data Collection AB,
Joel Palmius and Jonas Hauquier. The left arm mirrors the right arm.

Sources: https://github.com/makehumancommunity/makehuman/tree/master/makehuman/data
(`3dobjs/base.obj`, `rigs/default.mhskel`, `rigs/default_weights.mhw`).
License: https://creativecommons.org/publicdomain/zero/1.0/

`build_arm.py` reproduces the extraction from those three local files using
NumPy. `arm.bin` stores triangle vertices as little-endian position/normal
(six f32), joint indices (four u8), weights (four f32); 44 bytes per vertex.
Joint positions and hierarchy are in `arm.toml`. No runtime download is needed.

SHA-256 of the source files used for this extraction:

```text
8e761e6624b8f54536409135d1636da63b32486a90d4897f84e121d144f6fb4c  base.obj
99f179bce0aa850b45d4191a1d0d234c5851f881c057439470ded3bddf729a24  default.mhskel
0f3641d651ae3d00ad6b4ccee43142edb109d3bd909d27d9e4139ef1beed8625  default_weights.mhw
```

`build_grips.py` re-fits `grips.toml` with NumPy and SciPy, running the two knob
sizes in separate processes. Its coordinates refer to this arm mesh. Angles are
three flexions plus base spread for each digit, followed by thumb opposition
(all radians). Button/trackball poses use mesh surface contact points. These
are approximate animation poses, not measured human grasp or force data.
