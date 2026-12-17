"""Verification of the 'naive protocol' claims: what happens when label edges are
included in message passing and the decision threshold is optimised on the test set.

This script replicates the two common protocol choices and compares the model
ranking with the leakage-free protocol reported in the main analysis. It does NOT
alter any main-result files; output goes to results/naive_protocol.json.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as T  # noqa: E402
from model import build_hetero_data, build_model  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")


def train_naive(model_name, graph, train_labels, val_pairs, test_pairs, seed=42):
    T.set_seed(seed)
    all_labels = [tuple(x) for x in graph["labels"]]
    # the key difference: ALL label edges (train + validation + test) enter message passing
    data = build_hetero_data(graph, all_labels, T.DEVICE)
    in_dims = {nt: len(graph["features"][nt][0]) for nt in graph["features"]}
    edge_types = data.edge_types
    model = build_model(model_name, in_dims, edge_types=edge_types,
                        hidden=T.HIDDEN, layers=T.LAYERS, dropout=T.DROPOUT, heads=4).to(T.DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=T.LR, weight_decay=T.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=15, factor=0.5)
    n_comp = len(graph["nodes"]["compound"])
    n_dis = len(graph["nodes"]["disease"])
    known = set(all_labels)
    val_neg = T.sample_negatives(list(known), n_comp, n_dis, int(len(val_pairs) * T.NEG_RATIO),
                                 np.random.default_rng(seed))
    val_x = np.array(val_pairs + val_neg)
    val_y = np.array([1] * len(val_pairs) + [0] * len(val_neg))
    best_state, best_val_auc, patience_left = None, -1.0, T.PATIENCE
    for epoch in range(T.MAX_EPOCHS):
        model.train()
        train_neg = T.sample_negatives(list(known), n_comp, n_dis,
                                       int(len(train_labels) * T.NEG_RATIO),
                                       np.random.default_rng(seed + epoch))
        pairs = np.array(train_labels + train_neg)
        y = torch.tensor([1.0] * len(train_labels) + [0.0] * len(train_neg))
        c = torch.tensor(pairs[:, 0], dtype=torch.long)
        d = torch.tensor(pairs[:, 1], dtype=torch.long)
        opt.zero_grad()
        logits = model(data, c, d)
        loss = F.binary_cross_entropy_with_logits(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.eval()
        with torch.no_grad():
            prob_val = torch.sigmoid(model(data, torch.tensor(val_x[:, 0]),
                                           torch.tensor(val_x[:, 1]))).numpy()
        try:
            from sklearn.metrics import roc_auc_score
            val_auc = roc_auc_score(val_y, prob_val)
        except ValueError:
            val_auc = 0.5
        sched.step(-val_auc)
        if val_auc > best_val_auc + 1e-5:
            best_val_auc = val_auc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            patience_left = T.PATIENCE
        else:
            patience_left -= 1
            if patience_left <= 0:
                break
    model.load_state_dict(best_state)
    model.eval()
    test_neg = T.sample_negatives(list(known), n_comp, n_dis,
                                  int(len(test_pairs) * T.NEG_RATIO),
                                  np.random.default_rng(seed + 10_000))
    test_x = np.array(test_pairs + test_neg)
    test_y = np.array([1] * len(test_pairs) + [0] * len(test_neg))
    with torch.no_grad():
        test_prob = torch.sigmoid(model(data, torch.tensor(test_x[:, 0]),
                                        torch.tensor(test_x[:, 1]))).numpy()
    # threshold optimised on the TEST set (naive choice)
    return T.metrics(test_y, test_prob, threshold=None)


def main():
    graph = T.load_graph()
    labels = [tuple(x) for x in graph["labels"]]
    train, val, test = T.split_labels(labels, seed=42)
    out = {"note": "Naive protocol: all 154 label edges enter message passing; decision threshold optimised on the test set. Same split (seed 42) and five seeds as Table 1.",
           "n_test_pos": len(test), "models": {}}
    for name in ["mlp", "gcn", "rgcn", "hetgnn"]:
        runs = []
        for seed in T.SEEDS:
            res = train_naive(name, graph, train, val, test, seed=seed)
            runs.append(res)
            print(name, "seed", seed, "auc", round(res["auc"], 4), "auprc", round(res["auprc"], 4),
                  "f1", round(res["f1"], 4), flush=True)
        out["models"][name] = {
            "auc_mean": float(np.mean([r["auc"] for r in runs])),
            "auc_std": float(np.std([r["auc"] for r in runs])),
            "auprc_mean": float(np.mean([r["auprc"] for r in runs])),
            "auprc_std": float(np.std([r["auprc"] for r in runs])),
            "f1_mean": float(np.mean([r["f1"] for r in runs])),
            "f1_std": float(np.std([r["f1"] for r in runs])),
            "threshold_mean": float(np.mean([r["threshold"] for r in runs])),
            "runs": runs,
        }
        print(name, out["models"][name]["auc_mean"], out["models"][name]["auprc_mean"], flush=True)
    with open(os.path.join(RESULTS, "naive_protocol.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("saved naive_protocol.json")


if __name__ == "__main__":
    main()
