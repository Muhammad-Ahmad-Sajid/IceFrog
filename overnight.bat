call venv\Scripts\activate
python pair.py > results\log_pairs2.txt 2>&1
python train.py --mode vanilla --seed 1 --out results/vanilla_s1.csv > results\log_vanilla_s1.txt 2>&1
python train.py --mode tuner --freeze-after 20 --seed 1 --out results/tuner_after20_s1.csv > results\log_tuner_s1.txt 2>&1
python compare.py > results\compare.txt 2>&1