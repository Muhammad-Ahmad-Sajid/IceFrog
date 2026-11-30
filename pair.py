"""Run jobs alone, then in pairs on the same GPU. Saves results/pairs2.csv.
Feeds Novelty 2 (learned sharing slowdown) and Novelty 1 (energy when sharing)."""
import csv, itertools, random, re, subprocess, sys

JOBS = ([("resnet18", b, f) for b in (32, 64, 256) for f in (0, 6)] +
        [("mobilenet_v2", b, f) for b in (32, 64, 256) for f in (0, 14)])
WARMUP, SECONDS = 25, 40

def cmd(j):
    return [sys.executable, "train.py", "--bench", "--model", j[0], "--batch", str(j[1]),
            "--freeze", str(j[2]), "--warmup", str(WARMUP), "--seconds", str(SECONDS)]

def parse(out):
    m = re.search(r"BENCH (.*)", out or "")
    return dict(kv.split("=") for kv in m.group(1).split()) if m else None

solo = {}
for j in JOBS:
    r = subprocess.run(cmd(j), capture_output=True, text=True)
    solo[j] = parse(r.stdout)
    if solo[j] is None:
        print("FAILED solo", j, r.stderr[-500:]); continue
    print("solo", j, solo[j]["img_s"], "img/s", solo[j]["watts"], "W", solo[j]["util"], "% util", flush=True)

random.seed(1)
pairs = list(itertools.combinations_with_replacement([j for j in JOBS if solo.get(j)], 2))
random.shuffle(pairs)
pairs = pairs[:30]

with open("results/pairs2.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["a_model", "a_batch", "a_frozen", "b_model", "b_batch", "b_frozen",
                "a_solo_img_s", "b_solo_img_s", "a_solo_util", "b_solo_util", "a_solo_mem", "b_solo_mem",
                "a_solo_watts", "b_solo_watts", "a_kept", "b_kept", "pair_watts", "overlap"])
    for a, b in pairs:
        pa = subprocess.Popen(cmd(a), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        pb = subprocess.Popen(cmd(b), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        oa, ea = pa.communicate(); ob, eb = pb.communicate()
        ra, rb = parse(oa), parse(ob)
        if ra is None or rb is None:
            print("FAILED pair", a, b, (ea or "")[-300:], (eb or "")[-300:]); continue
        ov = (min(float(ra["end"]), float(rb["end"])) - max(float(ra["start"]), float(rb["start"]))) / SECONDS
        sa, sb = solo[a], solo[b]
        ka = float(ra["img_s"]) / float(sa["img_s"]); kb = float(rb["img_s"]) / float(sb["img_s"])
        pw = (float(ra["watts"]) + float(rb["watts"])) / 2
        w.writerow([*a, *b, sa["img_s"], sb["img_s"], sa["util"], sb["util"], sa["mem_gb"], sb["mem_gb"],
                    sa["watts"], sb["watts"], round(ka, 3), round(kb, 3), round(pw, 1), round(ov, 2)])
        f.flush()
        flag = "" if ov >= 0.9 else "   <-- windows did not overlap, ignore"
        print(f"pair {a} + {b}: keeps {ka:.2f} / {kb:.2f}, {pw:.1f} W, overlap {ov:.2f}{flag}", flush=True)
print("saved results/pairs2.csv")
