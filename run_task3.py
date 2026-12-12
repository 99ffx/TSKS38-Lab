"""Run all Task 3 experiments by executing task3_federated_learning.ipynb with papermill.

    python run_task3.py

Each run saves its curves to save/csv/ and an executed copy of the notebook to runs/.
"""
from pathlib import Path
import papermill as pm

experiments = []
for iid in [True, False]:
    experiments.append({"iid": iid})
    for B in [20, 60]:
        experiments.append({"iid": iid, "batch_size": B})
    for tau in [1, 10]:
        experiments.append({"iid": iid, "number_of_local_steps": tau})
    for K_S in [1, 10]:
        experiments.append({"iid": iid, "num_participating_users": K_S})
    for lr in [0.01, 0.001]:
        experiments.append({"iid": iid, "learning_rate": lr})

# FedProx
for mu in [0.1, 0.5, 0.8]:
    experiments.append({"iid": True, "mu": mu})
    experiments.append({"iid": False, "mu": mu})
    experiments.append({"iid": False, "mu": mu, "number_of_local_steps": 10})

# sparsification
for sp in ["random", "topk"]:
    for r in [0.1, 0.5, 0.8]:
        experiments.append({"iid": True, "sparsify_type": sp, "keep_ratio": r})
    experiments.append({"iid": False, "sparsify_type": sp, "keep_ratio": 0.8})

Path("runs").mkdir(exist_ok=True)
for i, params in enumerate(experiments):
    name = "_".join(f"{k}{v}" for k, v in params.items())
    print(f"[{i + 1}/{len(experiments)}] {name}")
    pm.execute_notebook("task3_federated_learning.ipynb", f"runs/{name}.ipynb", parameters=params)
