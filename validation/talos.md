# Talos F200i / F200X: datasheet against the simulator

Source: Thermo Fisher, Talos F200i S/TEM datasheet (materials science),
https://documents.thermofisher.com/TFS-Assets/MSD/Datasheets/talos-f200i-datasheet-materials-science.pdf
Status: **checked** = asserted by `talos_meets_its_datasheet` (crates/tem); **set** = a preset value;
**not modelled** = no such mechanism.

| Specification | Datasheet | Simulator | Status |
| --- | --- | --- | --- |
| TEM line resolution | ≤ 0.10 nm | lattice fringes to the information limit | not checked separately |
| TEM information limit | ≤ 0.12 nm (S-FEG / X-FEG), ≤ 0.11 nm (X-CFEG) | 0.111 nm (Cc 1.2 mm, 0.8 eV FWHM, 0.5 ppm HT and lens) | checked |
| STEM resolution | ≤ 0.16 nm (S-FEG / X-FEG), ≤ 0.14 nm (X-CFEG) | 0.43 Cs^1/4 λ^3/4 = 0.16 nm (Cs 1.2 mm) | checked |
| Gun | FEG, high-brightness FEG (X-FEG) or X-CFEG | X-FEG: 1.8e9 A/cm²/sr at 200 kV | set |
| Max. LACBED convergence (full) | ≥ 100 mrad | condenser aperture / probe angle range | not checked |
| Max. diffraction angle | 24° | camera length range | not checked |
| Z travel (standard holders) | ± 0.375 mm | `z_travel` clamps stage Z | checked |
| Max. alpha tilt (tomography holder) | ± 90° | ± 70° (standard-holder hard stop, shared) | not modelled |
| Specimen drift (standard holders) | ≤ 0.5 nm/min | random drift 0.48 nm/min | checked |
| STEM detectors | HAADF and / or on-axis BF/DF | HAADF, ADF, BF | set |
| EDS | Bruker XFlash 30, 100, Dual 100; motorised retractable; 129 eV | Super-X geometry; SDD resolution in `views.rs` | partly |
| Ceta 16M sensor | 4096 × 4096, 14 µm CMOS, on-axis, retractable | 14 µm pixel; 4k not the sim grid | partly |
| Ceta frame rate | 1 fps (4k), 8 (2k), 18 (1k), 25 (512); 40-320 fps enhanced | exposure-limited only | not modelled |
| Airlock pumping | oil- and vibration-free | airlock delay | set |
| Cold trap | standard; long-duration dewar ≥ 4 days (optional) | cold trap on / off | partly |
| Operating system | Windows 10 | n/a | n/a |
