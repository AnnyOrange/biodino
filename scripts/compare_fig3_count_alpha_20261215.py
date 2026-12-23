"""Compare the two shared Ridge penalties for CoNIC and LIVECell counting."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score

import bootstrap_locked_regression_20261210 as probes


DATASETS = ("conic-cell-count", "livecell-cell-count")
ALPHAS = (1000, 10000)
LARGE = "biodino_20tb_lw5_best"


def locked_rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        rows = [row for row in csv.DictReader(stream) if row["dataset"] in DATASETS]
    if len(rows) != 24 or any(float(row["alpha"]) != 1000 for row in rows):
        raise ValueError("Expected the 12 December 7 models at alpha 1000 on both count datasets")
    return rows


def fit(cache, locked, output):
    output.mkdir(parents=True, exist_ok=True)
    for row in locked_rows(locked):
        model, dataset = row["model"], row["dataset"]
        directory = cache / model / "global" / dataset
        source = json.loads((directory / "component_result.json").read_text())
        manifest = json.loads((directory / "sample_manifest.json").read_text())
        if any(source[key] != row[key] for key in ("model", "dataset", "checkpoint", "split_sha256")):
            raise ValueError(directory)
        if probes.manifest_digest(manifest) != row["split_sha256"]:
            raise ValueError("Split changed")
        train, targets, paths = probes.archive(directory, "train", model)
        test, labels, test_paths = probes.archive(directory, "test", model)
        probes.verify_order(paths, targets, manifest["train"])
        probes.verify_order(test_paths, labels, manifest["test"])
        predictions = {f"alpha{alpha}": probes.ridge(train, targets, test, alpha) for alpha in ALPHAS}
        baseline = predictions["alpha1000"]
        np.testing.assert_allclose([r2_score(labels, baseline), mean_absolute_error(labels, baseline)],
                                   [float(row["selected_r2"]), float(row["selected_mae"])], atol=1e-9, rtol=0)
        np.savez_compressed(output / f"{model}__{dataset}.npz", **predictions, true_label=labels,
                            split_sha256=row["split_sha256"], sample_id=[path for path, _ in manifest["test"]],
                            group_id=manifest["test_groups"])
        print(model, dataset, r2_score(labels, predictions["alpha10000"]), flush=True)


def write_table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(output):
    import collect_fig3_biopano_20261215 as fig

    receipt, _, arrays = fig.load_return()
    rows = locked_rows(fig.LOCKED.parent / "fm11_regression_collab_locked_alpha_20261207.csv")
    all_scores, pairs = [], []
    for dataset in DATASETS:
        entry = receipt["grid"][dataset]
        fig.check([entry["locked_alpha"], entry["extra_alpha"]] == list(ALPHAS), dataset)
        reference = fig.LOCKED / "results/gigapath/global" / dataset / "test_predictions.npz"
        with np.load(reference) as saved:
            ids, labels, groups = saved["sample_id"], saved["true_label"], saved["group_id"]
        fig.check(fig.strings(probes.identity(path) for path in ids) == entry["test_order_sha256"], dataset)
        np.testing.assert_array_equal(labels, arrays[f"grid__{dataset}__y"])
        predictions = {fig.BIO: {1000: arrays[f"grid__{dataset}__ridge_locked"],
                                 10000: arrays[f"grid__{dataset}__ridge_alpha1e4"]}}
        for row in rows:
            if row["dataset"] != dataset:
                continue
            model = row["model"]
            path = output / "predictions" / f"{model}__{dataset}.npz"
            with np.load(path) as saved:
                fig.check(str(saved["split_sha256"]) == row["split_sha256"], path)
                for key, expected in [("sample_id", ids), ("group_id", groups), ("true_label", labels)]:
                    np.testing.assert_array_equal(saved[key], expected)
                predictions[model] = {alpha: saved[f"alpha{alpha}"] for alpha in ALPHAS}
            with np.load(fig.LOCKED / "results" / model / "global" / dataset / "test_predictions.npz") as locked:
                fig.match(predictions[model][1000], locked["prediction"])
        fig.check(len(predictions) == 13 and LARGE in predictions, dataset)
        for alpha in ALPHAS:
            method = "locked" if alpha == 1000 else "extra"
            samples = {}
            for model, by_alpha in predictions.items():
                draws, group_count, _ = probes.grouped_bootstrap(labels, by_alpha[alpha], groups, dataset,
                                                                fig.REPS, fig.SEED)
                samples[model] = draws
            for index, (metric, scorer) in enumerate([("r2", r2_score), ("mae", mean_absolute_error)]):
                points = {model: scorer(labels, by_alpha[alpha]) for model, by_alpha in predictions.items()}
                fig.match(points[fig.BIO], entry[f"{method}_test_{metric}"])
                order = sorted(points, key=points.get, reverse=metric == "r2")
                ranked = [model for model in order if model != LARGE]
                for model in order:
                    score = fig.summarize("regression", dataset, method, metric, model, points[model],
                                          samples[model][:, index], len(labels), group_count, alpha)
                    score["rank_7b_and_fm11"] = ranked.index(model) + 1 if model in ranked else ""
                    all_scores.append(score)
                del points[LARGE]
                matrix = np.column_stack([samples[model][:, index] for model in points])
                comparisons = []
                fig.paired(comparisons, points, matrix, "regression", dataset, metric)
                pairs.extend(dict(alpha=alpha, **pair) for pair in comparisons)
                print(dataset, alpha, metric, [(model, round(points[model], 7)) for model in ranked[:4]])
    write_table(output / "plot_ready.csv", all_scores)
    write_table(output / "paired_vs_fm11.csv", pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--locked", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.cache:
        if not args.locked:
            parser.error("Provide --locked with --cache")
        fit(args.cache, args.locked, args.output / "predictions")
    else:
        compare(args.output)
