"""Frozen-feature kNN and fixed-budget probes on the canonical ID splits."""

import hashlib
import re
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def scores(y, prediction, classification):
    if classification:
        return {"balanced_accuracy": balanced_accuracy_score(y, prediction),
                "macro_f1": f1_score(y, prediction, average="macro", zero_division=0)}
    return {"mae": mean_absolute_error(y, prediction), "r2": r2_score(y, prediction)}


def knn_predict(train, labels, test, classification, k=20):
    gallery = torch.nn.functional.normalize(torch.as_tensor(train, device="cuda", dtype=torch.float32), dim=1)
    predictions = []
    for offset in range(0, len(test), 128):
        queries = torch.nn.functional.normalize(torch.as_tensor(test[offset:offset + 128], device="cuda",
                                                               dtype=torch.float32), dim=1)
        values, indices = (queries @ gallery.T).topk(min(k, len(train)), dim=1)
        weights = torch.softmax(values / 0.07, dim=1).cpu().numpy()
        neighbors = labels[indices.cpu().numpy()]
        if classification:
            classes = np.unique(labels)
            votes = (weights[:, :, None] * (neighbors[:, :, None] == classes)).sum(axis=1)
            predictions.append(classes[votes.argmax(axis=1)])
        else:
            predictions.append((weights * neighbors).sum(axis=1))
    return np.concatenate(predictions)


def predict_fewshot(x, y, xt, chosen, classification):
    probe = LogisticRegression(class_weight="balanced", max_iter=10000) if classification else Ridge(alpha=1.0)
    model = make_pipeline(StandardScaler(), probe)
    return model.fit(x[chosen], y[chosen]).predict(xt)


def summarize(budgets, trials):
    rows = []
    for budget in budgets:
        runs = [item for item in trials if item["budget"] == budget]
        if not runs:
            continue
        keys = runs[0]["metrics"]
        rows.append({"budget": budget, "n_trials": len(runs),
                     "mean": {k: float(np.mean([r["metrics"][k] for r in runs])) for k in keys},
                     "std": {k: float(np.std([r["metrics"][k] for r in runs], ddof=1)) for k in keys}})
    return rows


def evaluate(x, y, xt, yt, task, dataset, records):
    y = np.asarray(y).reshape(-1)
    classification = task == "classification"
    trials = []
    if dataset == "bbbc013":
        from dinov3.eval.bio_frozen_eval.probes import BBBC013_COMPOUND_ROWS
        rows = np.array([re.search(r"Channel\d+-\d+-([A-H])-\d+\.BMP$", Path(r[0]).name,
                                 re.IGNORECASE).group(1).upper() for r in records])
        targets = np.log1p(y)
        knn = np.empty(len(y))
        oof = {(b, s): np.empty(len(y)) for b in (1, 2, 3) for s in range(5)}
        for compound in BBBC013_COMPOUND_ROWS.values():
            for held in compound:
                test = rows == held
                eligible = sorted(set(compound) - {held})
                train = np.isin(rows, eligible)
                knn[test] = knn_predict(x[train], targets[train], x[test], False)
                for (budget, seed), prediction in oof.items():
                    picked = np.random.default_rng(seed).permutation(eligible)[:budget]
                    chosen = np.flatnonzero(np.isin(rows, picked))
                    prediction[test] = predict_fewshot(x, targets, x[test], chosen, False)
        for (budget, seed), prediction in oof.items():
            trials.append({"budget": budget, "seed": seed, "metrics": scores(targets, prediction, False)})
        return {"knn": scores(targets, knn, False), "fewshot": summarize((1, 2, 3), trials),
                "fewshot_trials": trials, "budget_unit": "calibration replicate rows per compound per OOF fold"}
    yt = np.asarray(yt).reshape(-1)
    if task not in {"classification", "regression"}:
        raise ValueError(f"Unsupported task {task}")
    prediction = knn_predict(x, y, xt, classification)
    budgets = (1, 5, 10, 20) if classification else (5, 10, 20, 50)
    groups = [np.flatnonzero(y == label) for label in np.unique(y)] if classification else [np.arange(len(y))]
    omitted = [n for n in budgets if n > min(map(len, groups))]
    for seed in range(5):
        rng = np.random.default_rng(seed)
        permutations = [rng.permutation(group) for group in groups]
        for budget in budgets:
            if budget in omitted:
                continue
            chosen = np.sort(np.concatenate([group[:budget] for group in permutations])).astype("<i8")
            p = predict_fewshot(x, y, xt, chosen, classification)
            trials.append({"budget": budget, "seed": seed, "support_sha256": hashlib.sha256(chosen.tobytes()).hexdigest(),
                           "n_support": len(chosen), "metrics": scores(yt, p, classification)})
    return {"knn": scores(yt, prediction, classification), "fewshot": summarize(budgets, trials),
            "fewshot_trials": trials, "unsupported_budgets": omitted,
            "budget_unit": "training examples per class" if classification else "training examples"}
