"""
6 state model 
"""
import json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import savgol_filter

# shared params
P = dict(
    G_basal=90.0,   # mg/dl
    k_X=5e-4,       # 1/min per (uU/ml)  insulin sensitivity
    T_I=10.0,       # min  plasma insulin clearance
    T_X=50.0,       # min  remote insulin action
    T_Y=16.0,       # min  interstitial (sensor) delay
    T_1=5.0,        # min  first-phase response
    T_2=20.0,       # min  second-phase response
)
CASES = {
    "nondiabetic": dict(T_G=32.45, k_G1=1.08, k_G2=0.107),
    "diabetic":    dict(T_G=1000.0, k_G1=0.0, k_G2=0.0),
}
PULSE_RATE, PULSE_START, PULSE_LEN = 10.0, 30.0, 5.0   # mg/dl/min, min, min
T_END, DT = 360.0, 1.0                                  # min
NOISE_SD = 3.0                                           # mg/dl
SG_WIN, SG_ORD = 21, 2                                   # samples (=min), poly order
SEED = 1


def u(t):
    return PULSE_RATE if PULSE_START <= t < PULSE_START + PULSE_LEN else 0.0


def rhs(t, s, c):
    G, I, X, Y, v1p, v2 = s
    TG, kG1, kG2 = c["T_G"], c["k_G1"], c["k_G2"]
    T1, T2 = P["T_1"], P["T_2"]
    v1 = v1p + kG1 / T1 * G
    dG = -G / TG - P["k_X"] * X * (G + P["G_basal"]) + u(t)
    dI = -I / P["T_I"] + v1 + v2
    dX = (-X + I) / P["T_X"]
    dY = (-Y + G) / P["T_Y"]
    dv1p = -v1p / T1 - kG1 / T1**2 * G
    dv2 = (-v2 + kG2 * G) / T2
    return [dG, dI, dX, dY, dv1p, dv2]


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


t = np.arange(0, T_END + DT, DT)
rng = np.random.default_rng(SEED)
out, series = {}, {}
for name, c in CASES.items():
    sol = solve_ivp(rhs, (0, T_END), np.zeros(6), args=(c,), t_eval=t,
                    method="LSODA", max_step=0.5, rtol=1e-8, atol=1e-10)
    G, I, X, Y, v1p, v2 = sol.y
    y_raw = Y + rng.normal(0, NOISE_SD, Y.size)
    y_smooth = savgol_filter(y_raw, SG_WIN, SG_ORD, mode="interp")
    dy = savgol_filter(y_raw, SG_WIN, SG_ORD, deriv=1, delta=DT, mode="interp")
    g_hat = y_smooth + P["T_Y"] * dy
    # ablation: correction on the raw signal with a finite-difference derivative
    g_naive = y_raw + P["T_Y"] * np.gradient(y_raw, DT)
    # sensitivity: wrong T_Y in the correction
    sens = {str(ty): rmse(y_smooth + ty * dy, G) for ty in (8, 12, 16, 20, 24)}
    # noise sweep (fresh noise per level, same seed family)
    sweep = {}
    for sd in (1, 3, 5, 8):
        r2 = np.random.default_rng(100 + sd)
        yr = Y + r2.normal(0, sd, Y.size)
        ys = savgol_filter(yr, SG_WIN, SG_ORD, mode="interp")
        dys = savgol_filter(yr, SG_WIN, SG_ORD, deriv=1, delta=DT, mode="interp")
        sweep[str(sd)] = dict(raw=rmse(yr, G), smoothed=rmse(ys, G),
                              corrected=rmse(ys + P["T_Y"] * dys, G))
    # smoothing-window sweep on the same noisy signal
    win = {}
    for w in (11, 21, 31, 41):
        ys = savgol_filter(y_raw, w, SG_ORD, mode="interp")
        dys = savgol_filter(y_raw, w, SG_ORD, deriv=1, delta=DT, mode="interp")
        gw = ys + P["T_Y"] * dys
        win[str(w)] = dict(corrected=rmse(gw, G), peak=float(gw.max()))
    pk = int(np.argmax(G)); pky = int(np.argmax(Y)); pkh = int(np.argmax(g_hat))
    out[name] = dict(
        rmse=dict(raw=rmse(y_raw, G), smoothed=rmse(y_smooth, G),
                  corrected=rmse(g_hat, G), naive_corrected=rmse(g_naive, G),
                  noiseless_Y=rmse(Y, G)),
        peak_G=float(G[pk]), t_peak_G=float(t[pk]),
        peak_Y=float(Y[pky]), t_peak_Y=float(t[pky]),
        peak_ghat=float(g_hat[pkh]), t_peak_ghat=float(t[pkh]),
        peak_I=float(I.max()), t_peak_I=float(t[np.argmax(I)]),
        G_at_120=float(G[t == 120][0]), G_at_360=float(G[-1]),
        t_back_10pct=float(t[(t > t[pk]) & (G < 0.1 * G[pk])][0]) if np.any((t > t[pk]) & (G < 0.1 * G[pk])) else None,
        TY_sensitivity=sens, noise_sweep=sweep, window_sweep=win,
    )
    series[name] = dict(t=t, G=G, I=I, Y=Y, y_raw=y_raw, y_smooth=y_smooth, g_hat=g_hat)

json.dump(out, open("results.json", "w"), indent=1)
np.savez("series.npz", **{f"{n}_{k}": v for n, d in series.items() for k, v in d.items()})
print(json.dumps(out, indent=1))