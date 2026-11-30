# !pip install gekko
# Copyright 2020 Petuum, Inc. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.



import copy
import logging
import numpy as np

from collections import OrderedDict
from mip import *
import numpy as np
import copy
import math
import sys 

LOG = logging.getLogger(__name__)
LOG.setLevel(logging.INFO)


class SimpleIceFrogPolicy(object):
    def __init__(self):
        self._prev_states = None
        self._prev_jobs = None
        self._prev_nodes = None
        # Utilization thresholds for cluster autoscaling.
        self._min_util = 0.35
        self._max_util = 0.65

    def _allocations_to_state(self, allocations, jobs, nodes):
        jobs_index = {key: idx for idx, key in enumerate(jobs)}
        nodes_index = {key: idx for idx, key in enumerate(nodes)}
        state = np.zeros((len(jobs), len(nodes)), dtype=int)
        for job_key, alloc in allocations.items():
            for node_key in (key for key in alloc if key in nodes_index):
                state[jobs_index[job_key], nodes_index[node_key]] += 1
        return state

    def _state_to_allocations(self, state, jobs, nodes):
        allocations = {}
        debug = False 
        for job_idx, job_key in enumerate(jobs):
            for node_idx, node_key in enumerate(nodes):
                count = state[job_idx, node_idx]
                if count == 0.5: 
                    allocations[job_key] = (node_key, 0.5)
                    debug = True 
                else: 
                    if job_key in allocations and isinstance(allocations[job_key], tuple): 
                        continue 
                    allocations.setdefault(job_key, []).extend([node_key] * int(count))
        
        return allocations

    def _adapt_prev_states(self, jobs, nodes):
        # Adapt the previously saved optimization states to initialize the
        # current genetic algorithm states.
        #shape = (len(self._prev_states), len(jobs), 2 * len(nodes))
        shape = (len(self._prev_states), len(jobs), len(nodes))
        states = np.zeros(shape, dtype=int)
        jobs_src = [i for i, key in enumerate(self._prev_jobs) if key in jobs]
        jobs_dst = [i for i, key in enumerate(jobs) if key in self._prev_jobs]
        placeholder = len(self._prev_nodes)  # Next placeholder node to copy.
        # Set allocations for physical (non-placeholder) nodes.
        nodes_index = {key: i for i, key in enumerate(self._prev_nodes)}
        for i, key in enumerate(nodes):
            if key in nodes_index:
                states[:, jobs_dst, i] = \
                    self._prev_states[:, jobs_src, nodes_index[key]]
            elif placeholder < self._prev_states.shape[2]:
                # New node, use allocations for a previous placeholder node.
                states[:, jobs_dst, i] = \
                    self._prev_states[:, jobs_src, placeholder]
                placeholder += 1
        return states

    def _select_result(self, values, max_nodes):
        if np.amin(values[:, 1]) > max_nodes:
            return None
        return np.argmin(np.where(values[:, 1] <= max_nodes, values[:, 0], 0))

    def _desired_nodes(self, utilities, values, nodes):
        idx = self._select_result(values, len(nodes))
        if idx is not None and \
                self._min_util <= utilities[idx] <= self._max_util:
            return len(nodes)
        target_util = (self._min_util + self._max_util) / 2
        best_util = np.inf
        best_val = 0.0
        best_nodes = len(nodes)
        for util, (val, num_nodes) in zip(utilities, values):
            if util > best_util and val < best_val:
                best_util = util
                best_val = val
                best_nodes = num_nodes
            elif util < best_util and val > best_val:
                continue
            elif abs(util - target_util) < abs(best_util - target_util):
                best_util = util
                best_val = val
                best_nodes = num_nodes
        return int(best_nodes)

    def optimize(self, jobs, nodes, base_allocations, node_template):
        """
        Run one optimization cycle of the Pollux scheduling policy.

        Arguments:
            jobs (dict): map from job keys to `JobInfo` objects which
                correspond to the incomplete jobs which should be optimized.
            nodes (dict): map from node keys to `NodeInfo` objects which
                correspond to the existing nodes in the cluster.
            base_allocations (dict): map from job keys to their current
                resource allocations, in the form of a list of a node key for
                each replica.
            node_template (NodeInfo): represents a node which can be requested,
                used to decide the cluster size for cluster auto-scaling.

        Returns:
            dict: map from job keys to their optimized resource allocations,
                in the form of a list of a node key for each replica.
        """

        # A job is considered pinned if it's non-preemptible *and* already has
        # an allocation.
        def ispinned(key, job):
            return not job.preemptible and base_allocations.get(key, []) != []

        # We sort the jobs based on min_replicas and then creation_timestamp,
        # so jobs wanting lower or no min_replicas guarantees are prioritized
        # ahead of those wanting higher min_replicas guarantees to avoid
        # underutilization of cluster. Within a same min_replicas value, they
        # will follow FIFO order. Pinned jobs are aggregated at front because
        # they already have an allocation and won't affect allocations of the
        # rest of the jobs.
        jobs = OrderedDict(sorted(jobs.items(),
                                  key=lambda kv: (not ispinned(kv[0], kv[1]),
                                                  kv[1].attained_service,
                                                  kv[1].creation_timestamp)))
        nodes = OrderedDict(  # Sort preemptible nodes last.
            sorted(nodes.items(), key=lambda kv: (kv[1].preemptible, kv[0])))
        #base_state = np.concatenate(
        #    (self._allocations_to_state(base_allocations, jobs, nodes),
        #     np.zeros((len(jobs), len(nodes)), dtype=int)), axis=1)
        base_state = \
            self._allocations_to_state(base_allocations, jobs, nodes)

        if self._prev_states is None:
            states = np.expand_dims(base_state, 0)
        else:
            states = self._adapt_prev_states(jobs, nodes)
        
        problem = Problem(list(jobs.values()), list(nodes.values()), base_state)
        solved_state = problem.solve() 
        allocations = np.zeros((len(jobs), len(nodes)), np.float32)
        cluster_state = np.array([node.resources['nvidia.com/gpu'] for node in nodes.values()], dtype=np.float32)
        job_to_allocations = [(job_id, job, allocated_gpu) for job_id, (job, allocated_gpu) in enumerate(zip(jobs, solved_state))]
        job_to_allocations = sorted(job_to_allocations, key=lambda x: -x[2])

        for job_id, _, allocated_gpu in job_to_allocations: 
            job_to_allocation = [0 for node in nodes]
            while allocated_gpu > 0: 
                node_id = np.argmax(cluster_state)
                free_gpu_num = cluster_state[node_id]
                if free_gpu_num >= allocated_gpu: 
                    job_to_allocation[node_id] = allocated_gpu
                    cluster_state[node_id] -= allocated_gpu
                    allocated_gpu = 0
                else: 
                    job_to_allocation[node_id] = free_gpu_num
                    cluster_state[node_id] -= free_gpu_num
                    allocated_gpu -= free_gpu_num
            for node_id, gpu_num in enumerate(job_to_allocation): 
                allocations[job_id][node_id] = gpu_num 

        return self._state_to_allocations(allocations, jobs, nodes), -1


class Problem(object):
    def __init__(self, jobs, nodes, base_state):
        """
        Multi-objective optimization problem used by PolluxPolicy to determine
        resource allocations and desired cluster size. Optimizes for the best
        performing cluster allocation using only the first N nodes. The cluster
        performance and N are the two objectives being optimized, resulting in
        a set of Pareto-optimal solutions.

        The optimization states are a 3-D array of replica assignments with
        shape (pop_size x num_jobs x num_nodes). The element at k, j, n encodes
        the number of job j replicas assigned to node n, in the kth solution.

        Arguments:
            jobs (list): list of JobInfo objects describing the incomplete jobs
                which need to be scheduled.
            nodes (list): list of NodeInfo objects describing the nodes in the
                cluster, in decreasing order of allocation preference.
            base_state (numpy.array): base optimization state corresponding to
                the current cluster allocations. Shape: (num_jobs x num_nodes).
        """
        assert base_state.shape == (len(jobs), len(nodes))
        self._jobs = jobs
        self._nodes = nodes
        self._base_state = base_state
        # Find which resource types are requested by at least one job.
        rtypes = sorted(set.union(*[set(job.resources) for job in jobs]))
        # Build array of job resources: <num_jobs> x <num_rtypes>. Each entry
        # [j, r] is the amount of resource r requested by a replica of job j.
        self._job_resources = np.zeros((len(jobs), len(rtypes)), np.int64)
        for j, job in enumerate(jobs):
            for r, rtype in enumerate(rtypes):
                self._job_resources[j, r] = job.resources.get(rtype, 0)
        # Build array of node resources: <num_nodes> x <num_rtypes>. Each
        # entry [n, r] is the amount of resource r available on node n.
        self._node_resources = np.zeros((len(nodes), len(rtypes)), np.int64)
        for n, node in enumerate(nodes):
            for r, rtype in enumerate(rtypes):
                self._node_resources[n, r] = node.resources.get(rtype, 0)
        # Calculate dominant per-replica resource shares for each job.
        shares = self._job_resources / np.sum(self._node_resources, axis=0)
        self._dominant_share = np.amax(shares, axis=1)
        # Change base goodput to fair-share goodput.
        fair_replicas = np.ceil(1.0 / self._dominant_share / len(self._jobs))
        fair_nodes = np.ceil(len(nodes) * self._dominant_share)
        self.power = 1
        self.max_allowed_replicas = sum([job.max_replicas for job in jobs])
        
        self.init_elastic_weight()
        if True: 
            from simulator import args 
            if args.obj == 'InstFair': 
                args.power  = 1
            power = args.power 
            self.THR_OBJ = args.obj
            # time_interval = args.interval 
            time_interval = 0 # TODO 
            self.power = power
            
                
            empty_jobs = list() 
            # water filling 
            cluster_capacity = args.min_nodes * 4
            assigned_weight_jobs = [job for job in jobs]
            TIME_NORM = 3600
            
            while len(assigned_weight_jobs) > 0: 
                fair_replicas = cluster_capacity / len(assigned_weight_jobs)
                remove_jobs = list() 
                if len(remove_jobs) == 0: 
                    for job in assigned_weight_jobs: 
                        job.fair_replicas = min(int(math.ceil(fair_replicas)), job.max_replicas)
                    assigned_weight_jobs = list() 
                
                for job in remove_jobs: 
                    assigned_weight_jobs.remove(job)
                    if 'llama' in job.name: 
                        job.fair_replicas = int(math.ceil(job.fair_replicas /4)) * 4
                
            for job in jobs: 
                if not hasattr(job.speedup_fn, "_goodput_fn"):
                    empty_jobs.append(job)
                    continue
                
                elastic_weight = self.elastic_weight[job.speedup_fn._elastic] * job.prior_weight
                fair_replicas = job.fair_replicas
                fair_nodes = fair_replicas // 4
                if fair_replicas % 4 > 0: fair_nodes += 1
                is_reproducible = hasattr(job.speedup_fn, 'predict_remaining_time') # TODO 
                # is_reproducible = False 
                # is_reproducible = True
                if is_reproducible: 
                    fair_goodput = max(job.speedup_fn.predict_remaining_time(fair_replicas), time_interval) / TIME_NORM
                else: 
                    fair_goodput = job.speedup_fn._goodput_fn.optimize(
                            num_nodes=fair_nodes, num_replicas=fair_replicas,
                            max_batch_size=job.speedup_fn._max_batch_size,
                            atomic_bsz_range=job.speedup_fn._atomic_bsz_range,
                            accumulation=job.speedup_fn._accumulation)[0]
                
                if self.THR_OBJ == 'FrozenShare': 
                    allow_replicas = [i for i in range(1, job.max_replicas + 1)]
                    if 'llama' in job.name: 
                        allow_replicas = [4] + [(i+1) * 4 for  i in range(1, job.max_replicas//4)]
                        
                    if is_reproducible: 
                        max_goodput = sys.maxsize 
                        for replicas in allow_replicas:   
                            cur_goodput = max(job.speedup_fn.predict_remaining_time(fair_replicas), time_interval) / TIME_NORM
                            max_goodput = min(cur_goodput, max_goodput)
                    else: 
                        max_goodput = 0 
                        for replicas in allow_replicas:   
                            my_nodes = replicas // 4
                            if replicas % 4 > 0: my_nodes += 1
                            my_replicas = replicas
                            cur_goodput = job.speedup_fn._goodput_fn.optimize(
                                num_nodes=my_nodes, num_replicas=my_replicas,
                                max_batch_size=job.speedup_fn._max_batch_size,
                                atomic_bsz_range=job.speedup_fn._atomic_bsz_range,
                                accumulation=job.speedup_fn._accumulation)[0]
                            max_goodput = max(cur_goodput, max_goodput)
                            # print(f'history max goodput {max_goodput} and cur goodput {cur_goodput}')
                            
                
                effective_metric_list = list() 
                if True: 
                    positive = 1 
                    if self.THR_OBJ == 'FrozenShare': 
                        positive = 1
                    if power < 0: 
                        effective_metric_list.append((0, 1000 * elastic_weight * positive))
                    else: 
                        effective_metric_list.append((0, 1e-3 * elastic_weight * positive))
                
                allow_replicas = [i for i in range(1, min(5, job.max_replicas + 1))]
                allow_replicas = allow_replicas + [i for i in range(8, job.max_replicas + 1, 1)]
                if 'llama' in job.name: 
                    allow_replicas = [4] + [(i+1) * 4 for  i in range(1, job.max_replicas//4)]
                
                init_batch_size = job.speedup_fn._goodput_fn._init_batch_size
                new_allow_replicas = list()
                for replica in allow_replicas: 
                    if replica < job.replica_lower_bound: 
                        continue
                    if replica > job.replica_upper_bound:
                        continue 
                    new_allow_replicas.append(replica)
                allow_replicas = new_allow_replicas
                
                GPUSharingDecay = 0.9
                if hasattr(args, 'GPUSharingThr') and args.GPUSharingThr > 0: 
                    GPUSharingDecay = args.GPUSharingThr / 100
                if getattr(args, 'belief', 'const') == 'learned' and job.speedup_fn._gpu_utilization_fn is not None:
                    from slowdown_model import predicted_kept
                    my_u = job.speedup_fn._gpu_utilization_fn
                    others = [j.speedup_fn._gpu_utilization_fn for j in jobs if j is not job
                              and getattr(j.speedup_fn, '_gpu_utilization_fn', None) is not None
                              and j.speedup_fn._gpu_utilization_fn <= 55]
                    other_u = sum(others) / len(others) if others else my_u   # expected partner
                    GPUSharingDecay = predicted_kept(my_u, other_u)
                
                # print('allow replicas {}'.format(allow_replicas))
                if job.speedup_fn._gpu_utilization_fn is not None and args.GPUSharing:
                    # error_scale = 1 + np.random.normal(0, 1) * args.GPUSharingError / 100  
                    error_scale = 1 - np.random.normal(0, 1) * args.GPUSharingError / 100
                    # import pdb; pdb.set_trace() 
                    if (job.speedup_fn._gpu_utilization_fn * error_scale <= 55 if getattr(args, 'share_rule', 'paper') == 'paper' else __import__('slowdown_model').predicted_kept(job.speedup_fn._gpu_utilization_fn, job.speedup_fn._gpu_utilization_fn) * 2 >= 1.2) and 'llama' not in job.name: 
                        # print("error scale for GPU sharing is ", error_scale, job.speedup_fn._gpu_utilization_fn, flush=True)
                        allow_replicas = [0.5] + allow_replicas
                        
                
                _eco = []   # Novelty 1: (index in list, GPUs, goodput or time, is_time)
                for i in allow_replicas:
                    delay = 30
                    factor = 1
                    num_replicas = i 
                    if num_replicas >= 1: 
                        num_nodes = num_replicas // 4 
                        if num_replicas % 4 > 0: num_nodes += 1
                        if is_reproducible: 
                            goodput = max(job.speedup_fn.predict_remaining_time(num_replicas) / TIME_NORM, time_interval)
                        else: 
                            goodput_info = job.speedup_fn._goodput_fn.optimize(
                                num_nodes=num_nodes, num_replicas=num_replicas,
                                max_batch_size=job.speedup_fn._max_batch_size,
                                atomic_bsz_range=job.speedup_fn._atomic_bsz_range,
                                accumulation=job.speedup_fn._accumulation)
                            goodput_fn = job.speedup_fn._goodput_fn
                            goodput = goodput_info[0]
                    else: 
                        num_nodes = 1
                        num_replicas = 1
                        if is_reproducible: 
                            goodput = max(job.speedup_fn.predict_remaining_time(num_replicas) / TIME_NORM, time_interval)
                        else: 
                            goodput_info = job.speedup_fn._goodput_fn.optimize(
                                num_nodes=num_nodes, num_replicas=num_replicas,
                                max_batch_size=job.speedup_fn._max_batch_size,
                                atomic_bsz_range=job.speedup_fn._atomic_bsz_range,
                                accumulation=job.speedup_fn._accumulation)
                            goodput_fn = job.speedup_fn._goodput_fn
                            goodput = goodput_info[0] * GPUSharingDecay
                            num_replicas = 0.5 
                    
                    _eco.append((len(effective_metric_list), 0.5 if i < 1 else i, goodput, is_reproducible))
                    if self.THR_OBJ == 'FrozenShare': 
                        
                        elastic_weight = 1
                        if is_reproducible: 
                            effective_metric_list.append(
                                (i, (max_goodput/goodput * factor) ** power * elastic_weight) # goodput is time 
                            )
                        else: 
                            effective_metric_list.append(
                                (i, (goodput/max_goodput * factor) ** power * elastic_weight) # FIXME: gaowei
                            )
                        if math.isnan(effective_metric_list[-1][-1]): 
                            import pdb; pdb.set_trace()
                        # print(f'max goodput {max_goodput}, cur goodput {goodput}')
                    elif self.THR_OBJ == 'InstFair': 
                        # factor = factor * np.maximum(job.staying_time - job.num_restarts * delay, 0.0) / (job.staying_time + delay)
                        lt_weight = (job.deserved_service + 1) / (1 + job.attained_service)
                        if is_reproducible: 
                            effective_metric_list.append(
                                (i, (fair_goodput/goodput * factor * lt_weight) ** power * elastic_weight) # goodput is time 
                            )
                        else: 
                            effective_metric_list.append(
                                (i, (goodput/fair_goodput * factor * lt_weight) ** power * elastic_weight)
                            )
                        
                    elif self.THR_OBJ == 'LongFair':
                        if is_reproducible: 
                            effective_time = goodput 
                            fair_time = fair_goodput
                        else: 
                            effective_time = (job.staying_time + max((job.max_progress - job.progress) / goodput * init_batch_size, time_interval)) / TIME_NORM
                            fair_time = (job.staying_time + max((job.max_progress - job.progress) / fair_goodput * init_batch_size , time_interval)) / TIME_NORM
                        
                        lt_weight = 1
                        factor = factor * np.maximum(job.staying_time - job.num_restarts * delay, 0.0) / (job.staying_time + delay)
                        effective_metric_list.append(
                            (i, (fair_time/effective_time * factor * lt_weight)**power * elastic_weight)
                        )
                    elif self.THR_OBJ == 'makespan': 
                        if is_reproducible: 
                            makespan = goodput / TIME_NORM
                        else: 
                            makespan = (job.max_progress - job.progress) / goodput * init_batch_size / TIME_NORM
                        # goodput, atomic_bsz, accum_steps, frozen_layer 
                        # goodput_info
                        # print('allocation {}, make span {}, goodput {}'.format(i, makespan * TIME_NORM, goodput))
                        if False: 
                            frozen_set = [0]
                            if goodput_info[-1] not in frozen_set: 
                                frozen_set.append(goodput_info[-1])
                            thr = goodput_fn.throughput(num_nodes, num_replicas, goodput_info[1], goodput_info[2], frozen_set)
                        
                        effective_metric_list.append(
                            (i, (makespan) * elastic_weight)
                        )
                    else: 
                        raise NotImplementedError
                    
                if getattr(args, 'lambda_e', 0.0) > 0 and _eco:
                    _u = job.speedup_fn._gpu_utilization_fn
                    _u = 1.0 if _u is None else min(_u / 100, 1.0)
                    def _energy(g, x, is_time):   # energy per unit of training progress
                        watts = g * args.p_idle + max(g, 1) * (args.p_max - args.p_idle) * _u
                        return watts * x if is_time else watts / max(x, 1e-12)
                    _es = [_energy(g, x, t) for _, g, x, t in _eco]
                    _emin = min(_es)
                    for (_idx, _g, _x, _t), _e in zip(_eco, _es):
                        _k, _m = effective_metric_list[_idx]
                        _pen = args.lambda_e * (_e / _emin - 1)
                        effective_metric_list[_idx] = (_k, _m + _pen if power < 0 else _m - _pen)
                job.effective_metric_list = effective_metric_list 
            
            for job in empty_jobs: 
                effective_metric_list = list() 
                effective_metric_list.append((0, (1e-3) ** power))
                for i in range(1, job.max_replicas + 1): 
                    effective_metric_list.append((i, i ** power))
                job.effective_metric_list = effective_metric_list 
            job.effective_metric_list = effective_metric_list 
        else: 
            raise NotImplementedError 

        self.jobs = jobs 
        self.nodes = nodes 
        

    def init_elastic_weight(self, ): 
        from simulator import args 
        assert hasattr(args, 'static_weight')
        assert hasattr(args, 'batch_weight')
        assert hasattr(args, 'layer_weight')
        self.elastic_weight = {
            'layer': args.layer_weight, 
            'batch': args.batch_weight, 
            'static': args.static_weight
        }
        
    def solve(self, max_seconds=5): 
        from simulator import args 
        cluster_capacity = 4 * args.min_nodes
        # model = Model(solver_name = GRB)
        model = Model(solver_name = CBC)
        var_len = sum([len(job.effective_metric_list) for job in self.jobs])
        X = [model.add_var(var_type=BINARY) for i in range(var_len)]
        obj_list = list() 
        required_resource_list = list() 
        cnt = 0 
        for job in self.jobs:
            for gpu, effective_metric in job.effective_metric_list: 
                # print(effective_metric)
                obj_list.append(X[cnt] * effective_metric) # whether add gpu weight, think for a while 
                required_resource_list.append(gpu)
                # print('gpu == {}, effective_metric {}'.format(gpu, effective_metric))
                cnt += 1
        
            
        if self.max_allowed_replicas >= cluster_capacity: 
            model += xsum(X[i] * required_resource_list[i] for i in range(var_len)) <= cluster_capacity
        else: 
            # model += xsum(X[i] * required_resource_list[i] for i in range(var_len)) <= cluster_capacity
            model += xsum(X[i] * required_resource_list[i] for i in range(var_len)) <= self.max_allowed_replicas

        # cluster_capacity_lower_bound = min(cluster_capacity)
        # model += xsum(X[i] * required_resource_list[i] for i in range(var_len)) >= cluster_capacity
        cnt = 0
        for job in self.jobs: 
            length = len(job.effective_metric_list)
            model.add_constr(xsum(X[i+cnt] for i in range(length)) == 1)
            cnt += length 
            
        if self.power < 0: 
            model.objective = minimize(xsum(obj_list[i] for i in range(len(obj_list))))
        else: 
            model.objective = maximize(xsum(obj_list[i] for i in range(len(obj_list))))
        model.optimize()
        cnt = 0 
        allocated_gpu = [0 for _ in range(len(self.jobs))]
        for idx, job in enumerate(self.jobs): 
            length = len(job.effective_metric_list)
            for i, (gpu, effective_metric) in enumerate(job.effective_metric_list): 
                if X[i+cnt].x is None: 
                    continue 
                if X[i+cnt].x > 0.5:
                    # if gpu == 0.5: 
                    #     import pdb; pdb.set_trace() 
                    allocated_gpu[idx] = gpu
                    if 'llama' in job.name and gpu < 4 and gpu > 0: 
                        import pdb; pdb.set_trace() 
            cnt += length
        # if (sum(allocated_gpu)) == 0 and len(allocated_gpu) > 2: 
        #     import pdb; pdb.set_trace()
        #     [job.name for job in self.jobs]
        #     [job.max_replicas for job in self.jobs]
        #     print([X[i].x for i in range(len(X))])
        return allocated_gpu


        
