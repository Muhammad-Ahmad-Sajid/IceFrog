"""Novelty 2: predict how much speed a job keeps when it shares the GPU with another job,
and compare with the paper's fixed 0.9. Uses results/pairs2.csv."""
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

df = pd.read_csv("results/pairs2.csv")
n0 = len(df)
df = df[df["overlap"] >= 0.9].reset_index(drop=True)
print(f"{len(df)} of {n0} pairs used (the others' measuring windows did not overlap)")

rows = []
for i, r in df.iterrows():
    for me, other in (("a", "b"), ("b", "a")):          # each pair gives two samples
        rows.append(dict(
            pair=i,
            my_util=r[f"{me}_solo_util"] / 100, my_mem=r[f"{me}_solo_mem"],
            my_step_ms=1000 * r[f"{me}_batch"] / r[f"{me}_solo_img_s"],
            other_util=r[f"{other}_solo_util"] / 100, other_mem=r[f"{other}_solo_mem"],
            other_step_ms=1000 * r[f"{other}_batch"] / r[f"{other}_solo_img_s"],
            kept=r[f"{me}_kept"]))
d = pd.DataFrame(rows)
d["util_sum"] = d.my_util + d.other_util
feats = ["my_util", "my_mem", "my_step_ms", "other_util", "other_mem", "other_step_ms", "util_sum"]
X, y, g = d[feats].values, d["kept"].values, d["pair"].values

# Evaluate on pairs the model has not seen (grouped cross-validation)
cv = GroupKFold(n_splits=5)
models = {"Linear regression": LinearRegression(),
          "Random forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=0)}
pred = {"Paper: constant 0.9": np.full(len(y), 0.9), "Best single constant": np.zeros(len(y))}
for name in models:
    pred[name] = np.zeros(len(y))
for tr, te in cv.split(X, y, g):
    pred["Best single constant"][te] = y[tr].mean()
    for name, m in models.items():
        pred[name][te] = m.fit(X[tr], y[tr]).predict(X[te])

print(f"\n{'Predictor':24s} {'mean error':>10s} {'worst error':>11s}")
for name, p in pred.items():
    err = np.abs(p - y)
    print(f"{name:24s} {err.mean():10.3f} {err.max():11.3f}")

lin = LinearRegression().fit(X, y)
print("\nLinear model (fitted on all pairs):")
print(f"  kept = {lin.intercept_:.3f} " + " ".join(f"{c:+.3f}*{f}" for c, f in zip(lin.coef_, feats)))

d["pred_0.9"] = pred["Paper: constant 0.9"]; d["pred_forest"] = pred["Random forest"]
d.to_csv("results/slowdown_eval.csv", index=False)

plt.figure(figsize=(6, 5))
plt.scatter(d["util_sum"], y, label="measured", color="black", s=25)
plt.scatter(d["util_sum"], pred["Random forest"], label="our model (unseen pairs)", marker="x", s=30)
plt.axhline(0.9, color="orange", ls="--", label="paper: always 0.9")
plt.xlabel("combined solo GPU utilisation of the pair"); plt.ylabel("speed each job keeps")
plt.legend(); plt.title("GPU sharing slowdown on RTX 4050 Laptop"); plt.tight_layout()
plt.savefig("results/slowdown.png", dpi=150)
print("\nsaved results/slowdown_eval.csv and results/slowdown.png")