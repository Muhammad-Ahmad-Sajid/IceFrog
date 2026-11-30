"""Novelty 1 (EcoFrog) patch for the authors' IceFrog simulator. Run once inside simulator-artifact.
Adds (defaults keep the original behaviour exactly):
  * cluster energy accounting, saved as energy_kwh in summary.json
  * --lambda_e X   EcoShare: IceFrog's objective + X * (extra energy of an option relative to its
                   most energy-efficient option). 0 = original IceFrog.
  * --p_idle, --p_max  GPU power model in watts: P = p_idle + (p_max - p_idle) * utilisation.
    Shape measured on our RTX 4050 Laptop (13.6 W idle, about 70 W busy, linear in utilisation:
    idle is about 19% of busy), scaled to a 300 W data-centre GPU."""

def patch(path, old, new, count=1):
    s = open(path, encoding="utf-8").read()
    if new in s:
        print(f"{path}: already patched"); return
    assert s.count(old) == count, f"{path}: expected {count} match(es), found {s.count(old)}"
    open(path, "w", encoding="utf-8").write(s.replace(old, new))
    print(f"{path}: patched")

# 1. Options
patch("simulator.py",
      'parser.add_argument("--fix_partner", default=False, type=ast.literal_eval, help="Novelty 2: use the real partner job")',
      'parser.add_argument("--fix_partner", default=False, type=ast.literal_eval, help="Novelty 2: use the real partner job")\n'
      'parser.add_argument("--lambda_e", type=float, default=0.0, help="Novelty 1: energy weight in the objective")\n'
      'parser.add_argument("--p_idle", type=float, default=57.0, help="Novelty 1: idle GPU power (W)")\n'
      'parser.add_argument("--p_max", type=float, default=300.0, help="Novelty 1: fully busy GPU power (W)")')

# 2. Energy accounting in every simulator step
patch("simulator.py",
      "        for job in self.jobs:\n            alloc_set = set(self.allocations.get(job.name, []))\n",
      "        # Novelty 1: cluster energy over this interval. Every GPU draws p_idle; busy GPUs add\n"
      "        # (p_max - p_idle) * utilisation of the job(s) on them.\n"
      "        if not hasattr(self, 'energy_j'):\n"
      "            self.energy_j = 0.0\n"
      "        _dyn = 0.0\n"
      "        for job in self.jobs:\n"
      "            if job.completion_time is not None or job.submission_time > self.current_time or not job.placement:\n"
      "                continue\n"
      "            try:\n"
      "                _u = min(job.application.get_gpu_util(job.atomic_bsz, getattr(job, 'current_frozen_layer', 0)) / 100, 1.0)\n"
      "            except Exception:\n"
      "                _u = 1.0\n"
      "            _g = 1 if getattr(job, 'sharing_placement', None) is not None else sum(job.placement)\n"
      "            _dyn += _g * _u\n"
      "        _gpus = self.num_nodes * self.num_gpus\n"
      "        self.energy_j += (_gpus * args.p_idle + (args.p_max - args.p_idle) * min(_dyn, _gpus)) * finegrained_seconds\n"
      "        for job in self.jobs:\n            alloc_set = set(self.allocations.get(job.name, []))\n")

# 3. Report energy
patch("simulator.py",
      '        return {\n            "jcts": jct_info, ',
      '        return {\n            "energy_kwh": getattr(self, "energy_j", 0.0) / 3.6e6,\n            "jcts": jct_info, ')
patch("simulator.py",
      'summary["deserved_service"][name] = info_dict["deserved_service"]',
      'summary["deserved_service"][name] = info_dict["deserved_service"]; summary.setdefault("energy_kwh", {})[name] = info_dict.get("energy_kwh", 0)',
      count=2)

# 4. EcoShare: record each option's energy, then penalise options that use more energy per unit of progress
patch("simple_icefrog.py",
      "                for i in allow_replicas:\n",
      "                _eco = []   # Novelty 1: (index in list, GPUs, goodput or time, is_time)\n"
      "                for i in allow_replicas:\n")
patch("simple_icefrog.py",
      "                            num_replicas = 0.5 \n                    \n                    if self.THR_OBJ == 'FrozenShare': \n",
      "                            num_replicas = 0.5 \n                    \n"
      "                    _eco.append((len(effective_metric_list), 0.5 if i < 1 else i, goodput, is_reproducible))\n"
      "                    if self.THR_OBJ == 'FrozenShare': \n")
patch("simple_icefrog.py",
      "                job.effective_metric_list = effective_metric_list \n            \n            for job in empty_jobs: ",
      "                if getattr(args, 'lambda_e', 0.0) > 0 and _eco:\n"
      "                    _u = job.speedup_fn._gpu_utilization_fn\n"
      "                    _u = 1.0 if _u is None else min(_u / 100, 1.0)\n"
      "                    def _energy(g, x, is_time):   # energy per unit of training progress\n"
      "                        watts = g * args.p_idle + max(g, 1) * (args.p_max - args.p_idle) * _u\n"
      "                        return watts * x if is_time else watts / max(x, 1e-12)\n"
      "                    _es = [_energy(g, x, t) for _, g, x, t in _eco]\n"
      "                    _emin = min(_es)\n"
      "                    for (_idx, _g, _x, _t), _e in zip(_eco, _es):\n"
      "                        _k, _m = effective_metric_list[_idx]\n"
      "                        _pen = args.lambda_e * (_e / _emin - 1)\n"
      "                        effective_metric_list[_idx] = (_k, _m + _pen if power < 0 else _m - _pen)\n"
      "                job.effective_metric_list = effective_metric_list \n            \n            for job in empty_jobs: ")
print("done")