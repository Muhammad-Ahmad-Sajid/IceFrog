"""Novelty 2, part 2: let our slowdown model decide which jobs may share a GPU
(instead of the paper's fixed 'utilisation <= 55%' rule). New option: --share_rule paper|learned"""

def patch(path, old, new):
    s = open(path, encoding="utf-8").read()
    if new in s:
        print(f"{path}: already patched"); return
    assert s.count(old) == 1, f"{path}: expected 1 match, found {s.count(old)}"
    open(path, "w", encoding="utf-8").write(s.replace(old, new))
    print(f"{path}: patched")

patch("simulator.py",
      'parser.add_argument("--fix_partner", default=False, type=ast.literal_eval, help="Novelty 2: use the real partner job")',
      'parser.add_argument("--fix_partner", default=False, type=ast.literal_eval, help="Novelty 2: use the real partner job")\n'
      'parser.add_argument("--share_rule", default="paper", choices=["paper", "learned"], help="Novelty 2: who may share a GPU")')

patch("simple_icefrog.py",
      "if job.speedup_fn._gpu_utilization_fn * error_scale <= 55 and 'llama' not in job.name: ",
      "if (job.speedup_fn._gpu_utilization_fn * error_scale <= 55 if getattr(args, 'share_rule', 'paper') == 'paper' "
      "else __import__('slowdown_model').predicted_kept(job.speedup_fn._gpu_utilization_fn, job.speedup_fn._gpu_utilization_fn) * 2 >= 1.2) "
      "and 'llama' not in job.name: ")
print("done")