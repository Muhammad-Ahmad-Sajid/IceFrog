import json, glob, os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
pts = []
for d in glob.glob("eco_l*"):
    p = os.path.join(d, "summary.json")
    if os.path.exists(p):
        s = json.load(open(p)); e = s["energy_kwh"]
        pts.append((float(d[len("eco_l"):]), s["mean"] / 3600, sum(e.values()) / len(e)))
pts.sort()
plt.figure(figsize=(6, 4.5))
plt.plot([p[1] for p in pts], [p[2] for p in pts], "o-")
for lam, t, e in pts:
    plt.annotate(f"λE = {lam:g}", (t, e), textcoords="offset points", xytext=(6, 6))
plt.xlabel("average job completion time (hours)"); plt.ylabel("cluster energy (kWh)")
plt.title("EcoFrog: time vs energy, 48-GPU simulator, load 1x"); plt.grid(alpha=.3); plt.tight_layout()
plt.savefig("ecofrog_tradeoff.png", dpi=150); print("saved ecofrog_tradeoff.png")