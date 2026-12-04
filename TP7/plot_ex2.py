import csv

import matplotlib.pyplot as plt

rows = [r for r in csv.DictReader(open("results_eval.csv"))
        if r["space"] == "h" and r["label_frac"] == "1.0"]
teacher = [r for r in rows if r["tag"].startswith("teacher")]
mine = [r for r in rows if r["tag"] == "e30"][0]
epochs = [int(r["ckpt_epoch"]) for r in teacher]

plt.figure(figsize=(8, 5))
for key, label, color in [("probe", "sonde linéaire", "tab:orange"), ("knn", "k-NN", "tab:blue")]:
    plt.plot(epochs, [100 * float(r[key]) for r in teacher], "o-", color=color,
             label=f"enseignant, {label}")
    plt.plot(30, 100 * float(mine[key]), "*", markersize=15, color=color,
             label=f"mon SimCLR (30 époques), {label}")
plt.xscale("log")
plt.xticks(epochs + [30], epochs + [30])
plt.minorticks_off()
plt.xlabel("époque du checkpoint (échelle log)")
plt.ylabel("précision sur le test (%)")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("captures/courbe_epoques.png", dpi=150)
