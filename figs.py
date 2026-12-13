import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = np.load("series.npz"); r = json.load(open("results.json"))
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
GREY, BLUE, ORANGE, BLACK = "#9a9a9a", "#1f5fbf", "#d9822b", "#222222"
names = [("nondiabetic", "Non-diabetic"), ("diabetic", "Diabetic")]

# Fig 1: G, Y and I for both patients
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharey=False)
for a, (n, lab) in zip(ax, names):
    t = d[n + "_t"]
    a.axvspan(30, 35, color="#eeeeee", label="glucose pulse")
    a.plot(t, d[n + "_G"], color=BLACK, lw=2, label="Plasma glucose G")
    a.plot(t, d[n + "_Y"], color=BLUE, lw=1.6, ls="--", label="Interstitial glucose Y")
    a.set_xlabel("Time (min)"); a.set_ylabel("Glucose above basal (mg/dl)")
    a.set_ylim(-12, 55)
    a2 = a.twinx(); a2.plot(t, d[n + "_I"], color=ORANGE, lw=1.4, label="Plasma insulin I")
    a2.set_ylim(-5, 30); a2.set_ylabel("Insulin above basal (µU/ml)", color=ORANGE)
    a2.spines["top"].set_visible(False)
    a.set_title(lab); a.set_xlim(0, 360)
h1, l1 = ax[0].get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
fig.legend(h1 + h2, l1 + l2, loc="lower center", ncol=4, frameon=False)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig("fig1_patients.png", dpi=200)

# Fig 2: estimation for both patients
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for a, (n, lab) in zip(ax, names):
    t = d[n + "_t"]
    a.plot(t, d[n + "_y_raw"], color=GREY, lw=0.8, label="Raw CGM (Y + noise)")
    a.plot(t, d[n + "_y_smooth"], color=BLUE, lw=1.5, ls="--", label="Smoothed CGM")
    a.plot(t, d[n + "_g_hat"], color=ORANGE, lw=1.8, label="Delay-corrected estimate")
    a.plot(t, d[n + "_G"], color=BLACK, lw=2, label="True plasma glucose G")
    a.set_xlim(0, 200); a.set_title(lab)
    a.set_xlabel("Time (min)"); a.set_ylabel("Glucose above basal (mg/dl)")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig("fig2_estimation.png", dpi=200)

# Fig 3: RMSE vs noise level
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
for a, (n, lab) in zip(ax, names):
    sw = r[n]["noise_sweep"]; sds = [int(k) for k in sw]
    for key, c, ls, txt in [("raw", GREY, "-", "Raw"), ("smoothed", BLUE, "--", "Smoothed"),
                            ("corrected", ORANGE, "-", "Delay-corrected")]:
        a.plot(sds, [sw[str(s)][key] for s in sds], marker="o", color=c, ls=ls, label=txt)
    a.set_xlabel("CGM noise standard deviation (mg/dl)"); a.set_title(lab); a.set_xticks(sds)
ax[0].set_ylabel("RMSE vs. true G (mg/dl)"); ax[0].legend(frameon=False)
fig.tight_layout(); fig.savefig("fig3_noise_sweep.png", dpi=200)

# Fig 4: sensitivity to assumed T_Y
fig, a = plt.subplots(figsize=(5.2, 3.4))
for (n, lab), c in zip(names, [BLACK, BLUE]):
    s = r[n]["TY_sensitivity"]; ks = [int(k) for k in s]
    a.plot(ks, [s[str(k)] for k in ks], marker="o", color=c, label=lab)
a.axvline(16, color=GREY, ls=":"); a.text(16.3, a.get_ylim()[1] * 0.97, "true $T_Y$ = 16 min", color="#555", va="top")
a.set_xlabel("$T_Y$ assumed in the correction (min)"); a.set_ylabel("RMSE vs. true G (mg/dl)")
a.legend(frameon=False); fig.tight_layout(); fig.savefig("fig4_TY_sensitivity.png", dpi=200)
print("ok")