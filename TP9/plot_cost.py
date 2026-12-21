"""TP9 : coût total (entraînement + inférence sur les trois plis) contre CRPS moyen."""
import csv
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

N = 8988                                                       # fenêtres de test par pli
rows = defaultdict(list)
for r in csv.DictReader(open("results.csv")):
    if "leak" not in r["model"] and not r["model"].endswith(("-ref", "-cpu")):
        rows[r["model"]].append(r)

fig, ax = plt.subplots(figsize=(8, 5))
for m, rs in rows.items():
    if m == "naive":                                           # CRPS trop élevé, écrase l'axe
        continue
    cost = sum(float(r["train_s"]) + float(r["infer_s_per_1k"]) * N / 1000 for r in rs)
    crps = sum(float(r["CRPS"]) for r in rs) / len(rs)
    print(f"{m:20s} coût {cost:7.1f} s  CRPS {crps:.4f}")
    ax.scatter(cost, crps)
    ax.annotate(m, (cost, crps), textcoords="offset points", xytext=(6, -12 if m == "patchtst" else 4), fontsize=9,
                ha="right" if cost > 100 else "left")
ax.set_xscale("log")
ax.set_xlabel("coût total sur les trois plis (s, échelle log)")
ax.set_ylabel("CRPS moyen")
ax.margins(x=0.2)
fig.tight_layout()
fig.savefig("figs/cout_crps.png", dpi=120)
print("figs/cout_crps.png")
