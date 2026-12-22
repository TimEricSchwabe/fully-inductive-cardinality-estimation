import yaml
import copy
from pathlib import Path


BASE = Path("configs/ws2627/base.yaml")
OUT = Path("configs/ws2627/runs")

EPOCHS = 300
SEEDS = [0,1,2]
CONDITIONINGS = {"all": "all", "false": "false"}
GNN_NEIGHBORHOOD = [-1, -1, -1, -1]

# dataset -> (query set, Overrides)
DATASETS = {
    "fano":  ("fano_queries",  {}),
    "ising": ("ising_queries", {"embedding_dim": 32}),
    "fano_unequal": ("fano_unequal_queries", {}),
    "fano_fanout": ("fano_fanout_queries", {}),
    "orthogonal": ("orthogonal_queries", {}),
    "two_clusters": ("two_clusters_queries", {}),
    "implication": ("implication_queries", {}),
    "path_dataset": ("path_queries", {}),
    "cycle_dataset": ("cycle_queries", {}),
    "fano_oversample": ("fano_queries", {"_dataset": "fano", "_train_queries": "fano_oversample_queries", "_conditionings": ["all"]}),
    "fano_nocounts": ("fano_queries", {"_dataset": "fano", "count_features": "none", "_conditionings": ["all"]}),
    "fano_rwpe8": ("fano_queries", {"_dataset": "fano", "random_walk_pe": 8, "_conditionings": ["all"]}),
    "fano_random": ("fano_queries", {"_dataset": "fano", "_conditionings": ["random"]}),
    "fano_random_oversample": ("fano_queries", {"_dataset": "fano", "_train_queries": "fano_oversample_queries", "_conditionings": ["random"]}),
    "fano_fix": ("fano_queries", {"_dataset": "fano", "_conditionings": ["all"]}),
    "fano_seedgain30": ("fano_queries", {"_dataset": "fano", "seed_gain": 30.0, "_conditionings": ["all"]}),
}

def data_entries(ds, qs, batch_size=8, train_qs=None):
    entry = {"dataset": ds, "batch_size": batch_size, "num_queries": 1000}
    return [{**entry,"queries": train_qs or qs, "type": "train"},
            {**entry, "queries": qs, "type": "validation"}]

def main():
    n=0;
    base = yaml.safe_load(BASE.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    for run, (qs, overrides) in DATASETS.items():
        overrides = dict(overrides)
        ds = overrides.pop("_dataset",run)
        train_qs = overrides.pop("_train_queries",None)
        conds= overrides.pop("_conditionings",list(CONDITIONINGS))
        for cond in conds:
            for seed in SEEDS:
                name = f"{run}_{cond}_s{seed}"
                config = copy.deepcopy(base)
                config.update(overrides)
                config.update({
                    "data": data_entries(ds, qs,train_qs=train_qs),
                    "Conditioning": cond,
                    "seed": seed,
                    "epochs": EPOCHS,
                    "GNNNeighborhood": GNN_NEIGHBORHOOD,
                    "output_dir": f"output/ws2627/{name}/",
                    "wandb_run_name": name,
                })
                file_config = OUT.joinpath(f"{name}.yaml")
                with open(file_config, "w") as f:
                    yaml.safe_dump(config, f, sort_keys=False)
                n+=1

                print(f"config for dataset {ds} with conditioning {cond} and seed {seed}")
    print(f"{n} configs created")

if __name__ == "__main__":
    main()

