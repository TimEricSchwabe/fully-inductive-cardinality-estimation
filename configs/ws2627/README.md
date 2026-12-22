# Configs for the ws2627 runs

Every run folder (`output/.../run_*/config.yaml`) also contains the resolved config that was actually used.
Generated configs are never edited by hand: changes go into the generator script.

## Committed configs (hand-made)

| Config | Code state | Purpose |
|---|---|---|
| `pilots/pilot_fano_*.yaml` (4) | 4bc405f (before sampler + node type fix; model code identical up to fc2a9b5) | Fano checks: long training (500/3000 epochs), lr 1e-3, neighbourhood 100 vs. full || `runs/fano_fix_nodrop_all_s0.yaml` | 871d911 (`seed_gain: 0`) | both fixes, no dropout, no seed_gain |
| `runs/fano_seedgain30_nodrop_all_s{0,1,2}.yaml` | 871d911 | both fixes + seed_gain 30, no dropout |
| `runs/fano_seedgain30_nodrop_oldsampler_all_s0.yaml` | 871d911 with sampler fix and node type fix reverted locally (uncommitted), seed_gain kept | tests whether the fixes are needed for seed_gain |
| `runs/fano_sc_all_s0_smoke.yaml` | 5850827 (merge of Tim's patches) | smoke test of seed_count_labels, 30 epochs |

## Generated configs (not committed, see .gitignore)

### `runs/` (75 files)
Regenerate with
    git checkout seedgain-runs && python scripts/make_configs.py

| Runs | Trained | Code state |
|---|---|---|
| `{fano,fano_unequal,fano_fanout,two_clusters,implication,orthogonal,path_dataset,cycle_dataset,ising}_{all,false}_s{0,1,2}` | 26.11.–02.12. | before sampler + node type fix (≤ fc2a9b5) |
| `fano_{oversample,nocounts,rwpe8}_all_s*`, `fano_random_random_s*`, `fano_random_oversample_random_s*` | 11.–12.12. | a78b386, before sampler + node type fix |
| `fano_fix_all_s0` | 15.12. | 871d911 with `seed_gain: 0` (both fixes) |
| `fano_seedgain30_all_s0` | 15.12. | 871d911 |

Deviation: the ising runs were trained with `epochs: 55` instead of 300.
Not run: `fano_fix_all_s{1,2}`, `fano_seedgain30_all_s{1,2}`.

### `runs_v2/` (81 files)
Regenerate with
    python scripts/make_configs_v2.py
Code state: sampler fix (Tim, 21e8f8b) + seed_count_labels (Tim, b1b9ae0) + node type fix (871d911).
Matrix: 9 datasets × {base_all, base_false, sc_all} × seeds {0,1,2}; `sc` = `relation_gnn.seed_count_labels: 4`.