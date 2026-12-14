# Experiments from the literature

End to end through the engine (`cargo run --release -p tem --example experiments`), in both modes: accurate (deterministic) and interactive (background bakes), the interactive one read once caught up; for damage also at once, before its bake lands.

| Experiment | Literature | Accurate | Interactive | Match |
|---|---|---|---|---|
| graphene knock-on, 60 kV (b) | none (Dyck et al. 2018) | 0.000 | 0.000 (at once 0.000) | yes |
| graphene knock-on, 80 kV (b) | none (Meyer et al. 2012) | 0.000 | 0.000 (at once 0.000) | yes |
| graphene knock-on, 90 kV (b) | 11 (+10/-5) mb (Susi et al. 2016) | 0.007 | 0.007 (at once 0.000) | yes |
| graphene knock-on, 100 kV (b) | 328 (+119/-87) mb (Susi et al. 2016) | 0.349 | 0.349 (at once 0.000) | yes |
| MoS2 S sputtering 60/70/80/90 kV (b), accurate | flat 55-80 kV, rising above (Speckmann et al. 2023) | 2.07 / 1.80 / 2.63 / 9.79 |  | yes |
| MoS2 S sputtering 60/70/80/90 kV (b), interactive | flat 55-80 kV, rising above (Speckmann et al. 2023) |  | 2.07 / 1.80 / 2.63 / 9.79 | yes |
| SWCNT atoms lost at 80/90/100/140 kV, 1e28 e/m2 | onset between 80 and 90 kV (86 kV, Smith & Luzzi 2001) | 0.000 / 0.687 / 0.863 / 0.994 | 0.000 / 0.687 / 0.863 / 0.994 | yes |
| HAADF Z exponent, single B, C, N, O, 60 kV (incoherent) | 1.64 (Krivanek et al. 2010) | 1.85 | 1.85 | **no** |
| HAADF Z exponent, single B, C, N, O, 60 kV (multislice) | 1.64 (Krivanek et al. 2010) | 1.88 | 1.88 | **no** |

| Image, knob dragged | Interactive settled | Interactive at the drag's end |
|---|---|---|
| HRTEM, Pt particle on a-C, 200 kV, 800 kx: focus -160 to -60 nm (Scherzer) | 0.000 | 0.044 |
| HRTEM, the same at Scherzer: magnification 400 to 800 kx | 0.008 | 0.041 |
| Thon rings, 5 nm a-C, 200 kV, 200 kx: focus -600 to -500 nm | 0.000 | 0.004 |
| SAED, Pt particles on a-C, 200 kV: specimen tilt 0 to 20 mrad | 0.000 | 0.002 |

## Notes

- Graphene: holes nucleated in intact lattice (atoms newly gone, touching none gone before), per atom still there and per dose, until 1 % of the atoms are gone, as vacancy creation in pristine areas was counted. Holes then grow (their edge atoms go far more easily): at 90 kV, 1e28 e/m^2 empties the 26 nm field.
- HAADF: elastic scattering alone gives Z^2.03-2.09 for B-O at these angles (Lobato and Cromer-Mann factors agree); the atoms' electrons add 18-30 % and bring it to ~1.85. Krivanek et al. measured 1.64 after deconvolving probe tails with a negative skirt, a power they note the deconvolution influences, and quote about Z^1.7 for Rutherford scattering.
- Interactive, at once: what the console shows before the background bake for the new dose lands (damage appears with it, about a second later).
- Magnification: the accurate mode serves a view from a bake up to 4/3 coarser than it wants, so after this drag it keeps the bake made at 760 kx; the interactive one rebakes once the knob rests. Against an 800 kx view set directly, the accurate image is 0.008 off and the interactive one 0.000.

Sources: Meyer et al., PRL 108, 196102 (2012); Susi et al., Nat. Commun. 7, 13040 (2016); Dyck et al., Nano Res. 11, 6217 (2018); Speckmann et al., arXiv:2302.10529 (2023); Smith & Luzzi, J. Appl. Phys. 90, 3509 (2001); Krivanek et al., Nature 464, 571 (2010).
