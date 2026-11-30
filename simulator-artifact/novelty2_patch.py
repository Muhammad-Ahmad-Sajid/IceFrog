"""Novelty 2 patch for the authors' IceFrog simulator. Run once inside simulator-artifact.
Adds three options (defaults keep the original behaviour exactly):
  --truth  authors|measured   real sharing slowdown: authors' formula, or our measured model
  --belief const|learned      what IceFrog assumes when it plans sharing: 0.9, or our model
  --fix_partner True|False    use the real partner job when computing the slowdown"""

def patch(path, old, new, count=1):
    s = open(path, encoding="utf-8").read()
    if new in s:
        print(f"{path}: already patched"); return
    assert s.count(old) == count, f"{path}: expected {count} match(es), found {s.count(old)}"
    open(path, "w", encoding="utf-8").write(s.replace(old, new))
    print(f"{path}: patched")

# 1. Our measured slowdown model (fitted on 21 pairs measured on an RTX 4050 Laptop GPU)
open("slowdown_model.py", "w", encoding="utf-8").write('''"""Novelty 2: speed a job keeps when it shares a GPU, learned from our measurements.
kept = 0.997 - 0.043 * (own utilisation) - 0.528 * (partner's utilisation), utilisation as a fraction."""
def predicted_kept(my_util, other_util):
    """my_util, other_util: GPU utilisation in percent, measured with the job running alone."""
    return min(max(0.997 - 0.043 * my_util / 100 - 0.528 * other_util / 100, 0.1), 1.0)
''')
print("slowdown_model.py: written")

# 2. New command-line options
patch("simulator.py",
      'parser.add_argument("--GPUSharingThr", type=int, default=90, help="threshold for GPU sharing")',
      'parser.add_argument("--GPUSharingThr", type=int, default=90, help="threshold for GPU sharing")\n'
      'parser.add_argument("--truth", default="authors", choices=["authors", "measured"], help="Novelty 2: real sharing slowdown")\n'
      'parser.add_argument("--belief", default="const", choices=["const", "learned"], help="Novelty 2: slowdown IceFrog assumes")\n'
      'parser.add_argument("--fix_partner", default=False, type=ast.literal_eval, help="Novelty 2: use the real partner job")')

# 3. Real slowdown: authors' formula or our measured model
patch("applications.py",
      "    def get_sharing_decay(self, local_util, other_util): \n        return min(max((120 - (local_util + other_util)) / 20, 0.1), 1)",
      "    def get_sharing_decay(self, local_util, other_util): \n"
      "        from simulator import args\n"
      "        if getattr(args, 'truth', 'authors') == 'measured':\n"
      "            from slowdown_model import predicted_kept\n"
      "            return predicted_kept(local_util, other_util)\n"
      "        return min(max((120 - (local_util + other_util)) / 20, 0.1), 1)")

# 4. Partner lookup: the original compares a job's allocation with itself, so it always picks
#    the first other job in the list. With --fix_partner True it finds a job sharing a GPU on the same node.
patch("simulator.py",
      "if another_job.name != job.name and allocations.get(job.name)[0] == alloc[0]: ",
      "if another_job.name != job.name and (allocations.get(job.name)[0] == alloc[0] if not args.fix_partner else "
      "(isinstance(allocations.get(another_job.name), tuple) and allocations.get(another_job.name)[0] == alloc[0])): ")

# 5. What IceFrog believes when it plans a shared GPU
patch("simple_icefrog.py",
      "                if hasattr(args, 'GPUSharingThr') and args.GPUSharingThr > 0: \n"
      "                    GPUSharingDecay = args.GPUSharingThr / 100\n",
      "                if hasattr(args, 'GPUSharingThr') and args.GPUSharingThr > 0: \n"
      "                    GPUSharingDecay = args.GPUSharingThr / 100\n"
      "                if getattr(args, 'belief', 'const') == 'learned' and job.speedup_fn._gpu_utilization_fn is not None:\n"
      "                    from slowdown_model import predicted_kept\n"
      "                    my_u = job.speedup_fn._gpu_utilization_fn\n"
      "                    others = [j.speedup_fn._gpu_utilization_fn for j in jobs if j is not job\n"
      "                              and getattr(j.speedup_fn, '_gpu_utilization_fn', None) is not None\n"
      "                              and j.speedup_fn._gpu_utilization_fn <= 55]\n"
      "                    other_u = sum(others) / len(others) if others else my_u   # expected partner\n"
      "                    GPUSharingDecay = predicted_kept(my_u, other_u)\n")
print("done")