set -e 
prefix="srun -p llm_s --gres=gpu:0 --cpus-per-task=4 "

for method in simple_icefrog simple_pollux optimus lucid 
do
    for ident in 1.0 2.0 3.0 4.0 
    do 
        # interval=300
        interval=120
        num_node=12
        for yaml in fairness-1
        do 
            save_dir=0_results/main/workload-$ident/$method
            mkdir -p $save_dir
            workload="workloads-$ident"
            GPUSharing=False
            if [[ $method == "simple_icefrog" ]]; then 
                GPUSharing=True
                interval=300
            fi 
            if [[ $method == "lucid" ]]; then 
                GPUSharing=True
                interval=30
            fi 
            
            
            if [[ $method == "simple_icefrog" ]]; then 
                save_dir=0_results/main/workload-$ident/$method-batch-fixed
                mkdir -p $save_dir
                $prefix python -u simulator.py --memory_scale=1.0 --policy=$method \
                    --batch_fixed=True \
                    --workload=$workload/ \
                    --GPUSharing=$GPUSharing \
                    --yaml=config/macro/$yaml.yaml \
                    --output=$save_dir \
                    --min-nodes=$num_node --interval=$interval --num-gpus=4 &
            fi 

            if [[ $method == "lucid" ]]; then 
                save_dir=0_results/main/workload-$ident/$method
                mkdir -p $save_dir
                $prefix python -u simulator.py --memory_scale=1.0 --policy=$method  \
                    --GPUSharing=$GPUSharing \
                    --workload=$workload/ \
                    --yaml=config/macro/$yaml.yaml \
                    --output=$save_dir \
                    --min-nodes=$num_node --interval=$interval --num-gpus=4 &
            fi 

            if [[ $method == "optimus" || $method == "simple_pollux" ]]; then 
                
                freeze=FreezeOut
                save_dir=0_results/main/workload-$ident/$method-$freeze
                mkdir -p $save_dir
                $prefix python -u simulator.py --memory_scale=1.0 --policy=$method  \
                    --freeze=$freeze \
                    --workload=$workload/ \
                    --yaml=config/macro/$yaml.yaml \
                    --output=$save_dir \
                    --GPUSharing=$GPUSharing \
                    --min-nodes=$num_node --interval=$interval --num-gpus=4 &
            fi 
            sleep 5
        done 
    
    done
    
done
wait 
# python exp/main/plot_workload_simple.py True