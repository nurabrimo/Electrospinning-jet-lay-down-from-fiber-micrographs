"""Reduced kinematic simulator of wet-electrospun fiber lay-down under two orthogonal sawtooth plate pairs.

Lay-down point velocity  v_P(t) = U_w e(alpha(t)) + v0 e(psi0) + dD/dt
  whipping: direction rotates at U_w / R_w (loop radius R_w), random sense per pass
  drift:    constant velocity v0 along axial direction psi0 (bath flow / focusing asymmetry)
  drive:    inertial response of the jet to a sawtooth force = double time integral of a sawtooth,
            i.e. the period-1 Bernoulli polynomial B3 (Fourier series sum_k sin(2 pi k x)/k^3).
            slow pair (100 Hz) along phi_s with peak-to-peak displacement S;
            fast pair (f_ratio x 100 Hz) along phi_s + 90 deg with displacement g S f_ratio^-2 (g = 1: pure inertia).
Fiber centerline  c(t) = P(t) + a(t) [cos(w t + b), sin(w t + b)],  a = r_c (1 - |v_P|/V)+ , w = V / r_c
  (coiling of a thread laid faster than its support moves; straight when |v_P| >= V).
Diameter  d = d_base exp(sig_d n(s)) sqrt(min(1, V/|v_P|))  (drawing when the support outruns the jet),
  n = unit Ornstein-Uhlenbeck noise along the fiber with 100 um correlation length.
Thin branches (probability p_thin per pass): d_base = rho d0, r_c -> rho r_c.
v4: each pass has its own base diameter d_base exp(sig_b N(0,1)) (between-fibre spread); sig_d is the spread along a fibre.
    The coil turning rate fluctuates (nuisance coil_m), so excess length is laid as irregular meanders as well as loops.
Units: micrometres and seconds.
"""
import numpy as np
from scipy.signal import lfilter
from scipy.ndimage import uniform_filter1d

F_SLOW = 100.0
B3_PP = 2 * np.sqrt(3) / 36            # peak-to-peak of x^3 - 1.5x^2 + 0.5x on [0, 1)

NAMES = ["logV", "logUw", "logRw", "logS", "logg", "dl_a", "dl_b", "phi_a", "phi_b", "logv0", "psi_a", "psi_b",
         "logrc", "logd0", "sigd", "pthin", "logrho", "logcov", "sigb"]
LO = np.array([-1.5, -1.5, 2.0, 1.5, -2.0, -1, -1, -1, -1, -3.0, -1, -1, 0.5, 0.3, 0.02, 0.0, -1.5, -0.5, 0.0])
HI = np.array([0.5, 0.5, 4.0, 4.0, 4.0, 1, 1, 1, 1, 0.0, 1, 1, 3.0, 1.85, 0.6, 0.9, -0.1, 0.6, 1.2])
LABELS = {"logV": r"$\log_{10} V$ (m s$^{-1}$)", "logUw": r"$\log_{10} U_w$ (m s$^{-1}$)", "logRw": r"$\log_{10} R_w$ ($\mu$m)",
          "logS": r"$\log_{10} S$ ($\mu$m)", "logg": r"$\log_{10} g$", "logv0": r"$\log_{10} v_0$ (m s$^{-1}$)",
          "logrc": r"$\log_{10} r_c$ ($\mu$m)", "logd0": r"$\log_{10} d_0$ ($\mu$m)", "sigd": r"$\sigma_d$",
          "pthin": r"$p_{thin}$", "sigb": r"$\sigma_b$", "logrho": r"$\log_{10} \rho$", "logcov": r"$\log_{10}$ coverage"}


def b3(x):
    return (x ** 3 - 1.5 * x ** 2 + 0.5 * x) / B3_PP


def db3(x):
    return (3 * x ** 2 - 3 * x + 0.5) / B3_PP


def unpack(theta):
    p = dict(zip(NAMES, np.asarray(theta, float)))
    q = dict(V=10 ** p["logV"] * 1e6, Uw=10 ** p["logUw"] * 1e6, Rw=10 ** p["logRw"], S=10 ** p["logS"], g=10 ** p["logg"],
             delta=(np.arctan2(p["dl_b"], p["dl_a"]) / (2 * np.pi)) % 1.0,
             phi=0.5 * np.arctan2(p["phi_b"], p["phi_a"]), v0=10 ** p["logv0"] * 1e6,
             psi=0.5 * np.arctan2(p["psi_b"], p["psi_a"]), rc=10 ** p["logrc"], d0=10 ** p["logd0"], sigd=p["sigd"],
             pthin=p["pthin"], rho=10 ** p["logrho"], cov=10 ** p["logcov"], sigb=p["sigb"])
    return q


def simulate_fibers(theta, fratio, rng, L=1300.0, margin=60.0, ds=2.0, max_len=20000.0):
    """Return list of fibers, each dict(xy=(n,2) um, d=(n,) um), in deposition order (first = deepest).
    The square domain [-L/2, L/2]^2 is the 250x field; fratio = 0 means no plate electrodes (control)."""
    q = unpack(theta)
    V = q["V"]
    es = np.array([np.cos(q["phi"]), np.sin(q["phi"])])
    ef = np.array([-es[1], es[0]])
    ev0 = q["v0"] * np.array([np.cos(q["psi"]), np.sin(q["psi"])])
    has_drive = fratio > 0
    ff = F_SLOW * fratio if has_drive else 0.0
    Af = q["g"] * q["S"] / max(fratio, 1) ** 2 if has_drive else 0.0
    Sd = q["S"] if has_drive else 0.0
    ubound = q["Uw"] + q["v0"] + 1.5 * (Sd * F_SLOW + Af * ff) + 1e-3
    half = L / 2 + margin
    fibers = []
    area_target = q["cov"] * L * L          # stop when projected fiber area reaches cov layers
    area = 0.0
    npts = 0
    coil_m = rng.uniform(0, 1)          # nuisance: 1 = regular coils, 0 = irregular meanders (random turning)
    coil_tc = rng.uniform(0.5, 3.0)     # nuisance: correlation time of the turning rate, in coil periods
    for k in range(4000):
        if area >= area_target or npts > 700000:
            break
        thin = rng.random() < q["pthin"]
        dbase = max(q["d0"] * q["rho"], 0.5) if thin else q["d0"]
        dbase = float(np.clip(dbase * np.exp(q["sigb"] * rng.normal()), 0.3, 150.0))   # between-fibre spread
        rc = max(q["rc"] * (q["rho"] if thin else 1.0), 1.0)
        step = min(ds, rc / 6.0)
        dt = step / (ubound + V)
        p0 = rng.uniform(-L / 2, L / 2, 2)
        a0, sense = rng.uniform(0, 2 * np.pi), rng.choice([-1.0, 1.0])
        ph_s, ph_f = rng.random(), rng.random()
        if fratio == 1:
            ph_f = (ph_s + q["delta"]) % 1.0
        beta, csense = rng.uniform(0, 2 * np.pi), rng.choice([-1.0, 1.0])
        nlen = int(max_len / step)

        def run(direction):
            """integrate from p0 in one time direction, in chunks, until the centerline has left the domain"""
            out_c, out_u = [], []
            Pend = p0.copy(); t0 = 0.0; total = 0
            chunk = 2000
            rr = np.exp(-dt * V / (2 * np.pi * rc * coil_tc)); eta = rng.normal(); phase = beta
            while total < nlen // 2:
                t = t0 + direction * dt * np.arange(1, chunk + 1)
                alpha = a0 + sense * q["Uw"] / q["Rw"] * t
                v = q["Uw"] * np.c_[np.cos(alpha), np.sin(alpha)] + ev0
                if has_drive:
                    v = v + np.outer(Sd * F_SLOW * db3((F_SLOW * t + ph_s) % 1.0), es) + np.outer(Af * ff * db3((ff * t + ph_f) % 1.0), ef)
                P = Pend + direction * np.cumsum(v, 0) * dt
                u = np.hypot(v[:, 0], v[:, 1])
                a = rc * np.clip(1 - u / V, 0, None)
                zz = rng.normal(size=chunk) * np.sqrt(1 - rr ** 2)
                en, _ = lfilter([1.0], [1.0, -rr], zz, zi=[rr * eta]); eta = en[-1]
                rate = coil_m + np.sqrt(1 - coil_m ** 2) * en
                ang = phase + direction * csense * V / rc * dt * np.cumsum(rate); phase = ang[-1]
                c = P + a[:, None] * np.c_[np.cos(ang), np.sin(ang)]
                out_c.append(c); out_u.append(u)
                Pend = P[-1]; t0 = t[-1]; total += chunk
                ins = (np.abs(c[:, 0]) < half) & (np.abs(c[:, 1]) < half)
                if not ins.any() and np.hypot(*Pend) > half * 1.5 + 2 * rc:
                    break
            return np.vstack(out_c), np.concatenate(out_u)

        cf, uf = run(+1.0)
        cb, ub = run(-1.0)
        c = np.vstack([cb[::-1], p0[None], cf]); u = np.concatenate([ub[::-1], [ub[0]], uf])
        # bending stiffness: a fibre cannot follow centreline features shorter than about its own diameter
        nw = int(1.5 * dbase / step)
        if nw > 2:
            c = uniform_filter1d(c, size=nw, axis=0, mode="nearest")
        nmax = len(c)
        inside = (np.abs(c[:, 0]) < half) & (np.abs(c[:, 1]) < half)
        if not inside.any():
            continue
        seg = np.hypot(*np.diff(c, axis=0).T)
        r1 = np.exp(-max(seg.mean(), 1e-3) / 100.0)
        z = rng.normal(size=nmax) * np.sqrt(1 - r1 ** 2)
        z[0] = rng.normal()
        n = lfilter([1.0], [1.0, -r1], z)
        d = dbase * np.exp(q["sigd"] * n) * np.sqrt(np.minimum(1.0, V / np.maximum(u, 1e-9)))
        d = np.maximum(d, 0.2)
        idx = np.nonzero(inside)[0]
        brk = np.nonzero(np.diff(idx) > 1)[0]
        for r in np.split(idx, brk + 1):
            if len(r) > 2:
                fibers.append(dict(xy=c[r].astype(np.float32), d=d[r].astype(np.float32), thin=thin))
                core = (np.abs(c[r, 0]) < L / 2) & (np.abs(c[r, 1]) < L / 2)
                area += float(np.sum(seg[np.clip(r, 0, len(seg) - 1)] * d[r] * core))
                npts += len(r)
    order = rng.permutation(len(fibers))
    return [fibers[i] for i in order]


def sample_prior(n, rng):
    return LO + (HI - LO) * rng.random((n, len(NAMES)))
