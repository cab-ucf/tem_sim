"""Bayesian calibration (NumPyro) of the beam-damage parameters the twin cannot derive, against published
measurements. Forward physics as in the source papers: McKinley-Feshbach knock-on averaged over the nucleus's
thermal velocity (Meyer et al. 2012), Kretschmer et al.'s (2020) excited channel scaled by the inelastic cross
section, H2 build-up with leakage. Writes posterior medians and 90 % intervals to crates/specimen/src/calibrated.toml,
which the Rust specimens read.  usage: python scripts/calibrate_damage.py"""
import pathlib
import jax, jax.numpy as jnp, numpy as np, numpyro, numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_median

MC2, U, C, A0, ER = 510998.95, 931.494102e6, 299792458.0, 0.52917721e-10, 13.605693
KB = 8.617333e-5
X, W = np.polynomial.hermite.hermgauss(40)


def malis(kv):
    e = kv / 1e3
    return (1 + e / 1022) / (1 + e / 511) ** 2 * e / jnp.log(2 * 10 * e / 14.5)


def inelastic(kv):  # relative inelastic cross section (the twin's sigma_in)
    return 1 / malis(kv)


def debye_v2(mass, debye, t=293.0):  # mean-square velocity per axis (m^2/s^2)
    x = debye / t
    u = (np.arange(256) + 0.5) * x / 256
    e = 9 * KB * t * (u ** 3 / np.expm1(u)).sum() * x / 256 / x ** 3 + 9 / 8 * KB * debye
    return e / (3 * mass * U) * C * C


def knock_on(kv, td, z, mass, v2):
    """McKinley-Feshbach cross section (barn) for threshold td (eV), nucleus moving along the beam (rms v2)."""
    pe, b2 = jnp.sqrt(kv * (kv + 2 * MC2)), 1 - 1 / (1 + kv / MC2) ** 2
    tmax = 2 * kv * (kv + 2 * MC2) / (mass * U) + 2 * pe * jnp.sqrt(2 * v2) * X / C
    x = jnp.maximum(tmax / td, 1.0)
    k = 4 * jnp.pi * A0 ** 2 * z ** 2 * (ER / MC2) ** 2 * (1 - b2) / b2 ** 2
    s = k * (x - 1 - b2 * jnp.log(x) + jnp.pi * z / 137.036 * jnp.sqrt(b2) * (2 * jnp.sqrt(x) - jnp.log(x) - 2))
    return (W * jnp.maximum(s, 0.0)).sum(-1) / jnp.sqrt(jnp.pi) / 1e-28


def fit(model, *a):
    m = MCMC(NUTS(model, init_strategy=init_to_median), num_warmup=1000, num_samples=2000, progress_bar=False)
    m.run(jax.random.PRNGKey(0), *a)
    return {k: np.asarray(v) for k, v in m.get_samples().items()}


# Graphene, 12C, STEM (Susi et al. 2016, Suppl. Table 1): kV, mb, -err, +err.
GRAPHENE = np.array([[85, 1.2, 0.5, 0.8], [90, 10.9, 4.8, 9.5], [95, 56.6, 16.7, 24.0], [100, 328, 87, 119]])


def graphene():
    kv, s = GRAPHENE[:, 0, None] * 1e3, GRAPHENE[:, 1]
    sd = 0.5 * np.log((s + GRAPHENE[:, 3]) / (s - GRAPHENE[:, 2]))
    def model():
        td = numpyro.sample("td", dist.TruncatedNormal(21.9, 1.0, low=15.0))  # DFT 21.4-23.1 eV
        mu = knock_on(kv, td, 6, 12.0, 3.17e5) * 1e3
        numpyro.sample("obs", dist.Normal(jnp.log(mu + 1e-6), sd), obs=np.log(s))
    return fit(model)


# MoS2, S sputtering (barn): lab, kV, sigma. Komsa et al. 2012 (80 kV); Kretschmer et al. 2020 (20-80 kV);
# Speckmann et al. 2023 (55-90 kV, per S site from Fig. 3); Parkin et al. 2016 ("of the order of 1e2 b" at 200 kV).
MOS2 = [(0, 80, 1.8)] + [(1, k, s) for k, s in [(20, 6.7), (30, 11.6), (40, 9.0), (60, 4.9), (80, 5.3)]] + \
       [(2, k, s) for k, s in [(55, 9.3), (60, 6.6), (65, 9.2), (70, 8.5), (75, 8.9), (80, 9.3), (85, 20), (90, 19)]] + \
       [(3, 200, 100.0)]


def mos2():
    lab, kv, s = (np.array(c) for c in zip(*MOS2))
    kv = kv[:, None] * 1e3
    v2 = debye_v2(32.06, 600.0)
    sd = np.where(lab == 3, 0.7, 0.25)
    def model():
        td = numpyro.sample("td", dist.TruncatedNormal(6.9, 0.3, low=4.0))  # DFT 6.5-7.1 eV (Komsa 2012; Kretschmer 2020)
        tx = numpyro.sample("td_exc", dist.TruncatedNormal(1.5, 0.5, low=0.5))
        mu_chi = numpyro.sample("log_chi", dist.Normal(np.log(2e-3), 1.5))
        tau = numpyro.sample("lab_spread", dist.HalfNormal(1.0))
        with numpyro.plate("labs", 4):
            chi = jnp.exp(numpyro.sample("lab_log_chi", dist.Normal(mu_chi, tau)))
        r = inelastic(kv[:, 0]) / inelastic(80e3)
        mu = knock_on(kv, td, 16, 32.06, v2) + chi[lab] * r * knock_on(kv, tx, 16, 32.06, v2)
        numpyro.sample("obs", dist.Normal(jnp.log(mu), sd), obs=np.log(s))
    return fit(model)


def amorphous_carbon():
    """Exit-face sputtering of amorphous carbon: ~8e-23 cm^2 at 200 keV (Egerton et al. 2009/2010)."""
    v2 = debye_v2(12.011, 600.0)
    def model():
        es = numpyro.sample("es", dist.LogNormal(np.log(7.4), 0.5))  # sublimation energy 7.4 eV
        numpyro.sample("obs", dist.Normal(jnp.log(knock_on(jnp.array([200e3]), es, 6, 12.011, v2)), 0.5), obs=np.log([80.0]))
    return fit(model)


def bubbling():
    """Bubbling onset in cold protein (as e/A^2 at 300 kV, continuous) and the H2 leak time: Cheng et al. 2014
    (120 kV, 17 e/A^2 pulses: onset in the 3rd pulse 10 s apart; ~3x the dose 10 min apart); Wu et al. 2012
    (~50 e/A^2 in one 0.5 s exposure)."""
    to300 = float(inelastic(120e3) / inelastic(300e3))
    def onset(dstar, tau, gap):  # pulses until the held gas reaches dstar (continuous in k)
        a, q = 17.0 * to300, jnp.clip(jnp.exp(-gap / tau), 1e-9, 1 - 1e-9)
        frac = 1 - dstar * (1 - q) / a
        k = jnp.log(jnp.where(frac > 0, frac, 1.0)) / jnp.log(q)
        return jnp.clip(jnp.where(frac > 0, k, 1e3), 1e-3, 1e3)
    def model():
        dstar = numpyro.sample("dstar", dist.LogNormal(np.log(60.0), 0.7))
        tau = numpyro.sample("escape", dist.LogNormal(np.log(1000.0), 1.5))
        fast, slow = onset(dstar, tau, 11.0), onset(dstar, tau, 601.0)
        numpyro.sample("cheng_fast", dist.Normal(fast, 0.6), obs=2.5)  # within the 3rd pulse
        numpyro.sample("cheng_ratio", dist.Normal(jnp.log(slow / fast), 0.3), obs=np.log(3.0))
        numpyro.sample("wu", dist.Normal(jnp.log(dstar), 0.4), obs=np.log(50.0))
    return fit(model)


def resin():
    """Epon at 300 kV, room temperature (Aronova et al. 2010; mass C 72 %, O 20 %, H 8 %): oxygen at 54 e/A^2,
    ~30 % of the mass by 68 e/A^2, 40 % in the end, oxygen 25 -> 9 at.% of C + O."""
    def kept(share, d, e):
        return 1 - share * (1 - jnp.exp(-e / d))
    def model():
        sh = numpyro.sample("h_share", dist.Beta(9, 1))
        dh = numpyro.sample("h_dose", dist.LogNormal(np.log(30.0), 0.7))
        so = numpyro.sample("o_share", dist.Beta(3, 1))
        sc = numpyro.sample("c_share", dist.Beta(2, 5))
        dc = numpyro.sample("c_dose", dist.LogNormal(np.log(80.0), 0.7))
        mass = lambda e: 72 * kept(sc, dc, e) + 20 * kept(so, 54.0, e) + 8 * kept(sh, dh, e)
        o, c = 0.25 * (1 - so), 0.75 * (1 - sc)
        numpyro.sample("loss68", dist.Normal(100 - mass(68.0), 4.0), obs=30.0)
        numpyro.sample("loss_end", dist.Normal(100 - mass(1e5), 4.0), obs=40.0)
        numpyro.sample("o_end", dist.Normal(o / (o + c), 0.015), obs=0.09)
    return fit(model)


def q(v):
    return [float(np.round(x, 4)) for x in np.quantile(v, [0.5, 0.05, 0.95])]


if __name__ == "__main__":
    fits = {"graphene": graphene(), "mos2": mos2(), "a-c": amorphous_carbon(), "bubbling": bubbling(), "resin": resin()}
    lines = ["# Written by scripts/calibrate_damage.py: posterior [median, 5 %, 95 %] of NumPyro fits to published",
             "# measurements (sources in the script). The twin uses the medians."]
    for name, f in fits.items():
        lines.append(f"\n[{name}]")
        for k, v in f.items():
            if k == "lab_log_chi":
                lines.append(f"lab_chi = {[q(np.exp(v[:, i])) for i in range(v.shape[1])]}")
            elif k == "log_chi":
                lines.append(f"chi = {q(np.exp(v))}")
            else:
                lines.append(f"{k} = {q(v)}")
    out = pathlib.Path(__file__).parents[1] / "crates/specimen/src/calibrated.toml"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
