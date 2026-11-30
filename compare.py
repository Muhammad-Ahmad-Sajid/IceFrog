import csv, glob
for f in sorted(glob.glob("results/*.csv")):
    if "unitvar" in f or "profile" in f or "pairs" in f:
        continue
    rows = list(csv.DictReader(open(f)))
    if not rows or "test_acc" not in rows[0]:
        continue
    line = f"{f:34s} final {float(rows[-1]['test_acc']):.4f}"
    for t in (0.92, 0.93, 0.94):
        hit = next((r for r in rows if float(r["test_acc"]) >= t), None)
        if hit is None:
            line += f"   {t}:     --          "
        else:
            e = f"{float(hit['energy_kj']):5.1f} kJ" if hit.get("energy_kj") else "    --  "
            line += f"   {t}: {float(hit['train_time_s'])/60:4.1f} min {e}"
    print(line)