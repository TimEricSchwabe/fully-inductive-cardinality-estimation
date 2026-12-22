"""Encoder states per layer for all nodes and all queries"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import torch

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
for p in (str(SCRIPTS_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from torch_geometric.loader import DataLoader
from train import initialize_model_components, prepare_batch
from utils.config import Config
from utils.data_helper import get_or_build_graph, load_data, preprocess_data
from utils.helper import process_seed, set_random_seeds
from utils.models import TrainingContext
from utils.neighborhood_sampler import MultigraphNeighborSampler

def load_model(ckpt_path: Path, device: str = "cpu"):
    run_dir = ckpt_path.parent.parent
    ck = torch.load(ckpt_path, map_location = device, weights_only = False)
    config = Config(**ck["config"])
    set_random_seeds(process_seed(config.seed))
    ctx = TrainingContext(config = config, device = device, run_dir = run_dir, log_dir = run_dir/"logs", checkpoint_dir = ckpt_path.parent)
    model = initialize_model_components(ctx, total_training_steps=1, model_state_dict = ck["model_state_dict"]).model
    model.eval()
    return model, config

def load_dataset(config):
    dc = config.data[0]
    dataset, (_eo, _ro, _ent_map, _rel_map), queries = load_data(dataset_name = dc.dataset, queries_name = dc.queries)
    queries = preprocess_data(queries, min_cardinality=config.min_cardinality, num_queries=dc.num_queries)
    dataset.factor_graph = get_or_build_graph(dataset, dc.dataset, "factor")
    return dataset, queries, dc

class LayerRecorder:
    """Records the states the encoder passes between its layers:
    [input of layer 1, ..., input of layer L, encoder output]  ->  L+1 states, each [bs, n_local, d]"""
    def __init__(self, enc):
        assert not enc.relation_attention and enc.embed_proj.space == "euclidean", \
                        "encoder output is not the state after the last layer for this config"
        assert not enc.training, "eval mode required: dropout sits between the layers"
        self.enc, self.x_in, self.out, self.handles = enc, {}, None, []

    def __enter__(self):
        for i, layer in enumerate(self.enc.layers):
            self.handles.append(layer.register_forward_pre_hook(self._pre(i), with_kwargs=True))
        self.handles.append(self.enc.register_forward_hook(self._post))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles = []

    def _pre(self, i):
        def hook(module, args, kwargs):
            x = args[0] if args else kwargs["x"]
            self.x_in[i] = x.detach().clone()
        return hook

    def _post(self, module, args, out):
        self.out = out.detach().clone()

    def clear(self):
        self.x_in.clear(); self.out = None

    def states(self):
        bs, n, d = self.out.shape
        return [self.x_in[i].view(bs, n, d) for i in range(len(self.enc.layers))] + [self.out]


def extract_all(model, dataset, queries, config, batch_size):
    """Run all queries through the model and record encoder states per layer.

    Returns
      states: float32 [n_queries, L+1, N, d], indexed by GLOBAL factor-graph node id;
              NaN for nodes that are not in the sampled subgraph of that batch
      meta:   list of per-query dicts
    """
    enc = model.embedding_model
    fg = dataset.factor_graph
    N, n_ent = fg.num_nodes, fg.original_num_nodes
    L, d = len(enc.layers), config.embedding_dim

    sampler = MultigraphNeighborSampler(num_neighbors=config.GNNNeighborhood)
    loader = DataLoader(queries, batch_size=batch_size, shuffle=False)
    states = np.full((len(queries), L + 1, N, d), np.nan, dtype=np.float32)
    meta, offset = [], 0

    with torch.no_grad(), LayerRecorder(enc) as rec:
        for qb in loader:
            bs = qb.num_graphs
            # global relation ids per query -- must be read BEFORE prepare_batch (remapped in place)
            e2g = qb.batch[qb.edge_index[0]]
            rels = [qb.edge_embedding_indices[e2g == g].tolist() for g in range(bs)]
            y = qb.y.view(-1).tolist()

            prep = prepare_batch(dataset, qb, config, sampler, type(model))
            graph, b = prep.entity_graph, prep.query_batch
            rec.clear()
            pred = model(data=graph, relation_graph=graph, batch=b,
                         graph_size=torch.tensor([prep.graph_num_edges])).view(-1)

            n_id = graph.n_id
            for l, s in enumerate(rec.states()):          # s: [bs, n_local, d]
                states[offset:offset + bs, l][:, n_id.numpy()] = s.numpy()

            # sanity check: local edge indices used by the decoder must map back to the query's relations
            e2g_local = b.batch[b.edge_index[0]]
            for g in range(bs):
                loc = b.edge_embedding_indices[e2g_local == g]
                assert (n_id[loc] - n_ent).tolist() == rels[g], (g, n_id[loc] - n_ent, rels[g])

            for g in range(bs):
                meta.append({
                    "query_idx": offset + g,
                    "relations": rels[g],
                    "true_cardinality": float(y[g]),
                    "prediction": float(pred[g]),          # log-cardinality (prediction_mode)
                    "subgraph_nodes": int(graph.num_nodes),
                    "subgraph_edges": int(graph.edge_index.shape[1]),
                })
            offset += bs
    return states, meta










if __name__ == "__main__":
    import argparse, csv, json
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=REPO_ROOT / (
        "output/ws2627/fano_seedgain30_nodrop_all_s0/run_2026-12-15_15-11-52/checkpoints/final_model.pt"))
    ap.add_argument("--batch-size", type=int, default=None, help="default: batch size from config")
    ap.add_argument("--output-dir", type=Path, default=REPO_ROOT / "output" / "encoder_layers")
    args = ap.parse_args()

    model, config = load_model(args.checkpoint)
    dataset, queries, dc = load_dataset(config)
    bsz = args.batch_size or dc.batch_size
    states, meta = extract_all(model, dataset, queries, config, bsz)

    # compare with the existing decoder extraction (only identical batching gives identical subgraphs)
    run_dir = args.checkpoint.parent.parent
    ref_csv = REPO_ROOT / "output/extraction" / run_dir.parent.name / run_dir.name / "queries.csv"
    if ref_csv.exists():
        ref = {int(r["query_idx"]): float(r["fice_prediction"]) for r in csv.DictReader(open(ref_csv))}
        diff = max(abs(m["prediction"] - ref[m["query_idx"]]) for m in meta)
        print(f"max |prediction - data_extraction| = {diff:.2e}  (batch size {bsz})")

    print("subgraph edges per batch:", sorted({m['subgraph_edges'] for m in meta}))
    print("NaN share in states:", float(np.isnan(states).mean()))

    out = args.output_dir / run_dir.parent.name / run_dir.name / f"bs{bsz}"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "states.npy", states)
    json.dump({"checkpoint": str(args.checkpoint), "batch_size": bsz,
               "n_ent": dataset.factor_graph.original_num_nodes,
               "n_rel": dataset.factor_graph.original_num_relations,
               "queries": meta}, open(out / "meta.json", "w"), indent=1)
    print("saved", out)

    # subgraph size by query type (relevant for batch size 1)
    FANO = [(0, 1, 2), (0, 3, 4), (0, 5, 6), (1, 3, 5), (1, 4, 6), (2, 3, 6), (2, 4, 5)]
    lines = set(map(frozenset, FANO))
    for name, cond in [("line", lambda r: frozenset(r) in lines),
                       ("non-line", lambda r: len(r) == 3 and frozenset(r) not in lines)]:
        sizes = {m["subgraph_edges"] for m in meta if cond(m["relations"])}
        print(f"3-stars {name}: subgraph edges {sorted(sizes)}")