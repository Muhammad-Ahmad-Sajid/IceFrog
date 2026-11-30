import json, glob, os, sys
prefix = sys.argv[1] if len(sys.argv) > 1 else "out_"
ref = sys.argv[2] if len(sys.argv) > 2 else "icefrog"
PAPER = {"lucid": 1.94, "optimus": 1.84, "pollux": 1.51}   # Table VII, physical cluster, load 1x
rows = []
for d in sorted(glob.glob(prefix + "*")):
    p = os.path.join(d, "summary.json")
    if os.path.exists(p):
        s = json.load(open(p))
        e = s.get("energy_kwh")
        e = sum(e.values()) / len(e) if e else None
        rows.append((d[len(prefix):], s["mean"] / 3600, e, {k: v / 3600 for k, v in s["avgs"].items()}))
base = next((r for r in rows if r[0] == ref), None)
print(f"{'Run':12s} {'avg JCT (h)':>11s} {'vs ' + ref:>12s} {'energy kWh':>11s} {'energy vs ' + ref:>18s} {'paper 1x':>9s}")
for n, m, e, avgs in rows:
    sp = f"{m / base[1]:.3f}x" if base else "-"
    et = f"{e:.1f}" if e is not None else "-"
    er = f"{e / base[2]:.3f}x" if (base and e is not None and base[2]) else "-"
    pp = f"{PAPER[n]:.2f}x" if n in PAPER else ""
    print(f"{n:12s} {m:11.3f} {sp:>12s} {et:>11s} {er:>18s} {pp:>9s}")