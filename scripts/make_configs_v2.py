import yaml
import copy
from pathlib import Path


BASE = Path("configs/ws2627/base.yaml")
OUT = Path("configs/ws2627/runs_v2")
OUT_DIR = "output/ws2627_v2"

EPOCHS = 300
SEEDS = [0,1,2]
CONDITIONINGS = {"all": "all", "false": "false"}
GNN_NEIGHBORHOOD = [-1, -1, -1, -1]


VARIANTS = {
    "base": ({}, ["all", "false"]),
    "sc": ({"relation_gnn": {"seed_count_labels": 4}}, ["all"]),
}

# dataset -> (query set, Overrides)

DATASETS = {
    "fano":  ("fano_queries",  {}),
    "fano_unequal": ("fano_unequal_queries", {}),
    "fano_fanout": ("fano_fanout_queries", {}),
    "orthogonal": ("orthogonal_queries", {}),
    "two_clusters": ("two_clusters_queries", {}),
    "implication": ("implication_queries", {}),
    "path_dataset": ("path_queries", {}),
    "cycle_dataset": ("cycle_queries", {}),
    "ising": ("ising_queries", {"embedding_dim": 32}),
}
def data_entries(ds, qs, batch_size=8, train_qs=None):
    entry = {"dataset": ds, "batch_size": batch_size, "num_queries": 1000}
    return [{**entry,"queries": train_qs or qs, "type": "train"},
            {**entry, "queries": qs, "type": "validation"}]

def deep_update(d, u):
    for k, v in u.items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            deep_update(d[k], v)
        else:
            d[k] = v

    return d

def main():
    n = 0
    base = yaml.safe_load(BASE.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    for run, (qs, overrides) in DATASETS.items():
        for variant, (var_overrides, conds) in VARIANTS.items():
            for cond in conds:
                for seed in SEEDS:
                    name = f"{run}_{variant}_{cond}_s{seed}"
                    config = copy.deepcopy(base)
                    deep_update(config, copy.deepcopy(overrides))
                    deep_update(config, copy.deepcopy(var_overrides))
                    config.update({
                        "data": data_entries(run, qs),
                        "Conditioning": cond,
                        "seed": seed,
                        "epochs": EPOCHS,
                        "GNNNeighborhood": GNN_NEIGHBORHOOD,
                        "output_dir": f"{OUT_DIR}/{name}/",
                        "wandb_run_name": name,
                    })
                    with open(OUT / f"{name}.yaml", "w") as f:
                        yaml.safe_dump(config, f, sort_keys=False)
                    n += 1
                    print(f"{name}")
    print(f"{n} configs created")

if __name__ == "__main__":
    main()

