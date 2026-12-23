"""Audit the returned 7B predictions and compute matched Fig. 3 test bootstraps."""

import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, mean_absolute_error, r2_score

from bootstrap_locked_regression_20261210 import ROW_ALPHAS, grouped_bootstrap, identity

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924"
SOURCE = BASE / "7b_collab/dino_vae_7b_fig3_prediction_export_20261215.zip"
OUT = BASE / "fm18_idtongji/fig3_bootstrap_20261215"
LOCKED = BASE / "fm18_idtongji/regression_locked_alpha_bootstrap_20261210"
PAPER = ROOT / "outputs/02_eval_runs/unified_paper"
FIG = ROOT / "plot/fig3/fig3_csv_20261210"
BIO = "e4880ld094_26383"
CHECKPOINT = "faf076b685a165f22c7d76a74bdc183e2c881963338f96e3d9fa7e525d6d56ce"
REPS = 2000
SEED = 20261021


def read_csv(path):
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def strings(values):
    return sha("\n".join(map(str, values)).encode())


def check(condition, context):
    if not condition:
        raise ValueError(context)


def match(actual, expected, tolerance=1e-9):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=tolerance, equal_nan=False)


def load_return():
    with zipfile.ZipFile(SOURCE) as archive:
        check(archive.testzip() is None, "CRC")
        files = {Path(name).name: archive.read(name) for name in archive.namelist()}
    info = json.loads(files["receipt.json"])
    few = json.loads(files["fewshot_knn.json"])
    for receipt, filename, expected in [
        (info, "predictions.npz", "5e285b9b1ffba568fac062a20a4fc4aad2ac004aa9a95a79d46d5a2bf96fab73"),
        (few, "knn_predictions.npz", "2a5bd42d4397fb2526821b9281d94880a36a6aad39dec43a302f4c6aad116e2b"),
    ]:
        check(receipt["checkpoint_sha256"] == CHECKPOINT and not receipt["missing"], filename)
        check(receipt["script_sha256"] == expected, receipt["script"])
        check(sha(files[filename]) == receipt[filename.replace(".", "_") + "_sha256"], filename)
    check(not info["registered_mismatch"] and not info["dec07_mismatch"], "receipt mismatch")
    check(info["sweep_script_sha256"] == "ddb2220b8b478e05e11617dca7ba3b969f996c7b76dc8ae1d628df573895e4ee", "sweep")
    check(set(info["registered"]) == set(few["datasets"]) | {"allen-cell-volume"}, "registered")
    check(len(few["datasets"]) == 12 and len(info["segmentation"]) == len(info["grid"]) == 4, "coverage")
    arrays = {}
    for name in ("predictions.npz", "knn_predictions.npz"):
        with np.load(io.BytesIO(files[name]), allow_pickle=False) as values:
            arrays.update(values)
    return info, few["datasets"], arrays


def weights(strata, size):
    generator = np.random.default_rng(SEED)
    for start in range(0, REPS, 128):
        count = min(128, REPS - start)
        block = np.zeros((count, size))
        for indices in strata:
            block[:, indices] = generator.multinomial(len(indices), np.full(len(indices), 1 / len(indices)), size=count)
        yield block


def summarize(family, dataset, method, metric, model, point, draws, size, groups, alpha=""):
    scale = 1 if metric == "mae" else 100
    check(draws.shape == (REPS,) and np.isfinite(draws).all(), (model, dataset, method))
    low, high = np.quantile(draws * scale, [.025, .975])
    return dict(family=family, dataset=dataset, model=model, method=method, metric=metric, alpha=alpha,
                scale="native" if scale == 1 else "x100", plot_mean=point * scale,
                plot_sd=np.std(draws * scale, ddof=1), ci95_low=low, ci95_high=high, n_test=size,
                n_groups=groups, n_bootstrap=REPS, uncertainty="grouped test bootstrap SD")


def paired(rows, points, samples, family, dataset, metric):
    scale = 1 if metric == "mae" else 100
    comparisons = []
    for index, model in enumerate(list(points)[1:], 1):
        delta = points[BIO] - points[model]
        difference = samples[:, 0] - samples[:, index]
        low, high = np.quantile(difference, [.025, .975])
        extreme = np.count_nonzero(np.abs(difference - delta) >= abs(delta) - 1e-12)
        comparisons.append(dict(family=family, dataset=dataset, metric=metric, reference=model,
                                biopano_minus_reference=delta * scale, ci95_low=low * scale,
                                ci95_high=high * scale, p_centered_two_sided=(1 + extreme) / (REPS + 1)))
    adjusted = 0
    for rank, item in enumerate(sorted(comparisons, key=lambda row: row["p_centered_two_sided"])):
        adjusted = max(adjusted, (len(comparisons) - rank) * item["p_centered_two_sided"])
        item["p_holm_per_dataset_metric"] = min(1, adjusted)
    rows.extend(comparisons)


def global_predictions(model, dataset, entry):
    path = PAPER / "results" / model / "global" / dataset / "test_predictions.npz"
    with np.load(path) as saved:
        labels = saved["true_label"].astype(float if dataset == "allen-cell-volume" else np.int64)
        groups = saved["group_id"]
        ids, prediction = saved["sample_id"], saved["prediction"]
        if strings(ids) != entry["sample_id_order_sha256"]:
            with np.load(PAPER / "results/gigapath/global" / dataset / "test_predictions.npz") as reference:
                expected = reference["sample_id"]
            lookup = {name: index for index, name in enumerate(ids)}
            check(len(lookup) == len(ids) == len(expected) == len(set(expected)), path)
            order = [lookup[name] for name in expected]
            ids, prediction, groups, labels = [values[order] for values in (ids, prediction, groups, labels)]
        check(strings(ids) == entry["sample_id_order_sha256"], (path, "ids"))
        check(strings(groups) == entry["group_id_order_sha256"], (path, "groups"))
        check(sha(labels.tobytes()) == entry["true_label_sha256"], (path, "target"))
        return labels, groups, prediction


def fewshot(dataset, entry, metadata, trials):
    manifest = json.loads((PAPER / "results/gigapath/global" / dataset / "sample_manifest.json").read_text())
    ids, labels = zip(*manifest["train"])
    labels = np.array(labels, dtype=np.int64)
    check(strings(ids) == metadata["train_order_sha256"] and sha(labels) == metadata["train_label_sha256"], dataset)
    check(metadata["test_order_sha256"] == entry["sample_id_order_sha256"] and
          metadata["test_label_sha256"] == entry["true_label_sha256"], dataset)
    groups = [np.flatnonzero(labels == label) for label in np.unique(labels)]
    lookup = {(item["seed"], item["budget"]): item for item in metadata["fewshot_trials"]}
    check(len(lookup) == len(metadata["fewshot_trials"]) == 60, dataset)
    for seed in range(20):
        generator = np.random.default_rng(seed)
        order = [generator.permutation(group) for group in groups]
        for budget in (5, 10, 20):
            item = lookup[seed, budget]
            support = np.sort(np.concatenate([group[:budget] for group in order])).astype("<i8")
            check(sha(support) == item["support_sha256"] and len(support) == item["n_support"], item)
            trials.append(dict(dataset=dataset, seed=seed, shots=budget, n_support=len(support),
                               support_sha256=sha(support), **item["metrics"]))


def classification(dataset, entry, metadata, arrays, models, scores, pairs, trials):
    fewshot(dataset, entry, metadata, trials)
    predictions = {BIO: arrays[f"cls__{dataset}__prediction"]}
    for model in models:
        labels, groups, predictions[model] = global_predictions(model, dataset, entry)
    predictions["knn"] = arrays[f"knn__{dataset}__prediction"]
    points = {model: balanced_accuracy_score(labels, pred) for model, pred in predictions.items()}
    match(points[BIO], entry["reported"]["balanced_accuracy"])
    match(points["knn"], metadata["knn"]["balanced_accuracy"])
    match(f1_score(labels, predictions["knn"], average="macro"), metadata["knn"]["macro_f1"])
    names, codes = np.unique(groups, return_inverse=True)
    classes, targets = np.unique(labels, return_inverse=True)
    counts = np.zeros((len(names), len(classes), 1 + len(points)))
    correct = np.column_stack([np.ones(len(labels))] + [pred == labels for pred in predictions.values()])
    np.add.at(counts, (codes, targets), correct)
    present = [np.flatnonzero(counts[:, label, 0]) for label in range(len(classes))]
    strata = present if sum(map(len, present)) == len(names) else [np.arange(len(names))]
    samples = []
    for block in weights(strata, len(names)):
        recalls = []
        for label, indices in enumerate(present):
            totals = block[:, indices] @ counts[indices, label]
            recalls.append(totals[:, 1:] / totals[:, :1])
        samples.append(np.mean(recalls, axis=0))
    draws = np.concatenate(samples)
    for index, (model, point) in enumerate(points.items()):
        method = "knn" if model == "knn" else "linear"
        scores.append(summarize("classification", dataset, method, "balanced_accuracy",
                                BIO if method == "knn" else model, point, draws[:, index], len(labels), len(names)))
    del points["knn"]
    paired(pairs, points, draws[:, :-1], "classification", dataset, "balanced_accuracy")


def regression(dataset, entry, arrays, models, scores, pairs):
    if dataset == "allen-cell-volume":
        labels, groups, _ = global_predictions("gigapath", dataset, entry)
        methods = {"registered": (arrays["reg__allen-cell-volume__prediction"], 1)}
    else:
        with np.load(LOCKED / "results/gigapath/global" / dataset / "test_predictions.npz") as reference:
            labels, groups = reference["true_label"], reference["group_id"]
            check(strings(identity(path) for path in reference["sample_id"]) == entry["test_order_sha256"], dataset)
        check(sha(labels) == entry["y_sha256"], dataset)
        np.testing.assert_array_equal(labels, arrays[f"grid__{dataset}__y"])
        expected = {"bbbc005": 1, "bbbc013": ROW_ALPHAS}.get(dataset, 1000)
        check(expected == entry["locked_alpha"], dataset)
        if dataset == "bbbc013":
            np.testing.assert_array_equal(groups, arrays["grid__bbbc013__outer_held_row"])
        alpha = expected if dataset != "bbbc013" else "A/B/E/F/H=1000, C/D/G=10000"
        methods = {"locked": (arrays[f"grid__{dataset}__ridge_locked"], alpha),
                   "knn": (arrays[f"grid__{dataset}__knn"], "")}
        if dataset in ("conic-cell-count", "livecell-cell-count"):
            check(entry["extra_alpha"] == 10000, dataset)
            methods["extra"] = arrays[f"grid__{dataset}__ridge_alpha1e4"], 10000
    for method, (prediction, alpha) in methods.items():
        draws, count, _ = grouped_bootstrap(labels, prediction, groups, dataset, REPS, SEED)
        for index, metric in enumerate(("r2", "mae")):
            point = r2_score(labels, prediction) if metric == "r2" else mean_absolute_error(labels, prediction)
            if dataset == "bbbc013" and metric == "r2":
                masks = [np.isin(groups, list(compound)) for compound in ("ABCD", "EFGH")]
                point = np.mean([r2_score(labels[mask], prediction[mask]) for mask in masks])
            match(point, entry["reported"][metric] if method == "registered" else entry[f"{method}_test_{metric}"])
            scores.append(summarize("regression", dataset, method, metric, BIO, point, draws[:, index],
                                    len(labels), count, alpha))
            if method != "locked":
                continue
            points = {BIO: point}
            samples = [draws[:, index]]
            for model in models + ["biodino_20tb_lw5_best"]:
                folder = LOCKED / "results" / model / "global" / dataset
                record = json.loads((folder / "component_result.json").read_text())
                check(record["bootstrap_seed"] == SEED and record["alpha"] == str(alpha), folder)
                check(sha((folder / "bootstrap_draws.npz").read_bytes()) == record["bootstrap_draws_sha256"], folder)
                with np.load(folder / "bootstrap_draws.npz") as previous:
                    reference = previous[metric]
                value = record["metrics"][metric]["value"]
                scores.append(summarize("regression", dataset, method, metric, model, value, reference,
                                        len(labels), count, alpha))
                if model in models:
                    points[model] = value
                    samples.append(reference)
            paired(pairs, points, np.column_stack(samples), "regression", dataset, metric)


def dice(counts):
    numerator = 2 * np.diagonal(counts, axis1=-2, axis2=-1)
    return (numerator / (counts.sum(-1) + counts.sum(-2))).mean(axis=-1)


def segmentation(dataset, entry, arrays, models, scores, pairs, seed_table):
    prefix = f"seg__{dataset}__"
    index = arrays[prefix + "sample_index"]
    counts = arrays[prefix + "confusion"].astype(np.int64)
    check(sha(index) == entry["sample_index_sha256"] and np.all(counts >= 0), dataset)
    np.testing.assert_array_equal(index, np.arange(entry["n_images"]))
    store = PAPER / "statistics/segmentation_counts"
    with np.load(store / f"gigapath__{dataset}__formal-static-v1__E20.npz") as saved:
        ids = saved["sample_identity"]
        groups, codes = np.unique(ids[:, 1], return_inverse=True)
        np.testing.assert_array_equal(groups, saved["groups"])
        check(len(set(saved["strata"])) == 1, dataset)
    check(len(groups) == {"cellpose": 68, "monuseg": 14, "livecell": 9, "tissuenet": 1324}[dataset], dataset)
    classes = entry["n_classes"]
    grouped = np.zeros((len(groups), classes, classes))
    np.add.at(grouped, codes, counts)
    matrices = {BIO: grouped}
    for model in models:
        tag = "segmentation_refit" if (model, dataset) == ("genbio_pathfm", "monuseg") else "segmentation"
        root = PAPER / "results" / model / tag / dataset
        folder, = root.glob("*/E20")
        paths = [folder / f"seed{seed}/component_result.json" for seed in range(5)]
        values = [json.loads(path.read_text())["test"]["mDice"] for path in paths]
        seed_table.append(dict(dataset=dataset, model=model, mean_x100=100 * np.mean(values),
                               seed_sd_x100=100 * np.std(values, ddof=1), source=str(folder.relative_to(ROOT)),
                               **{f"seed{seed}_x100": score * 100 for seed, score in enumerate(values)}))
        path = store / f"{model}__{dataset}__{folder.parent.name}__E20.npz"
        if path.is_file() and model != "gigapath":
            with np.load(path) as saved:
                np.testing.assert_array_equal(ids, saved["sample_identity"])
                np.testing.assert_array_equal(groups, saved["groups"])
                check(saved["source_result_sha256"][0] == sha(paths[0].read_bytes()), path)
                matrices[model] = saved["counts"][0]
        else:
            with np.load(folder / "seed0/test_semantic_predictions.npz") as saved:
                np.testing.assert_array_equal(index, saved["sample_index"])
                truth, prediction = saved["true_label"], saved["prediction"]
            check(sha(truth.tobytes()) == entry["true_label_sha256"], (model, dataset, "segmentation labels"))
            if model == "gigapath":
                np.testing.assert_array_equal([sha(image.tobytes()) for image in truth], ids[:, 2])
            totals = np.zeros_like(grouped)
            for position, (target, pred) in enumerate(zip(truth, prediction)):
                valid = target != 255
                pixel_code = target[valid].astype(np.int64) * classes + pred[valid]
                hist = np.bincount(pixel_code, minlength=classes ** 2).reshape(classes, classes)
                np.testing.assert_array_equal(hist.sum(-1), counts[position].sum(-1))
                totals[codes[position]] += hist
            matrices[model] = totals
        match(dice(matrices[model].sum(0)), values[0], 1e-6)
        np.testing.assert_array_equal(matrices[model].sum(-1), grouped.sum(-1))
    points = {model: dice(matrix.sum(0)) for model, matrix in matrices.items()}
    match(points[BIO], entry["reported_mDice"])
    flattened = np.stack(list(matrices.values()), axis=1).reshape(len(groups), -1)
    draws = np.concatenate([dice((block @ flattened).reshape(len(block), len(points), classes, classes))
                            for block in weights([np.arange(len(groups))], len(groups))])
    for position, (model, point) in enumerate(points.items()):
        scores.append(summarize("segmentation", dataset, "E20_seed0", "mDice", model, point,
                                draws[:, position], len(index), len(groups)))
    paired(pairs, points, draws, "segmentation", dataset, "mDice")


def export(scores, pairs, trials, seed_table):
    primary = [row for row in scores if row["method"] in {"locked", "linear", "E20_seed0"}]
    lookup = {(row["dataset"], row["model"], row["metric"]): row for row in primary}
    check(len(lookup) == len(primary) == 296 and len(trials) == 720 and len(pairs) == 264, "coverage")
    differences = []
    for filename in ("classification.csv", "regression_locked_alpha.csv", "segmentation.csv"):
        for old in read_csv(FIG / filename):
            current = lookup[old["dataset"], old["model"], old["metric"]]
            if current["family"] == "segmentation" and current["model"] != BIO:
                delta = current["plot_mean"] - float(old["plot_seed0"])
                if abs(delta) > .0001:
                    differences.append(dict(dataset=current["dataset"], model=current["model"],
                                            old_seed0=old["plot_seed0"], verified_seed0=current["plot_mean"]))
            else:
                match(current["plot_mean"], float(old["plot_mean"]), 1e-8 if filename.startswith("regression") else .0051)
    OUT.mkdir(exist_ok=True)
    write_csv("plot_ready.csv", primary)
    write_csv("biopano_7b.csv", [row for row in scores if row["model"] == BIO])
    write_csv("extra_probes.csv", [row for row in scores if row["method"] in {"registered", "extra", "knn"}])
    write_csv("paired_vs_fm11.csv", pairs)
    write_csv("fewshot_7b.csv", trials)
    write_csv("fm11_segmentation_five_seeds.csv", seed_table)
    write_csv("segmentation_audit.csv", differences)
    validation = dict(source=SOURCE.name, sha256=sha(SOURCE.read_bytes()), checkpoint_sha256=CHECKPOINT,
                      script_sha256=sha(Path(__file__).read_bytes()), seed=SEED, replicates=REPS, ddof=1,
                      matched_classifier_datasets=12, matched_segmentation_datasets=4,
                      locked_regressions=4, fewshot_support_hashes=len(trials), matched_comparisons=len(pairs),
                      plot_rows=len(primary), segmentation_seed0_revisions=differences)
    (OUT / "validation.json").write_text(json.dumps(validation, indent=2, allow_nan=False) + "\n")


def main():
    info, few, arrays = load_return()
    models = list(dict.fromkeys(row["model"] for row in read_csv(FIG / "classification.csv") if row["model"] != BIO))
    scores, pairs, trials, seed_table = [], [], [], []
    for dataset, entry in info["segmentation"].items():
        print("Segmentation", dataset, flush=True)
        segmentation(dataset, entry, arrays, models, scores, pairs, seed_table)
    for dataset, entry in info["registered"].items():
        if dataset in few:
            classification(dataset, entry, few[dataset], arrays, models, scores, pairs, trials)
        else:
            regression(dataset, entry, arrays, models, scores, pairs)
    for dataset, entry in info["grid"].items():
        regression(dataset, entry, arrays, models, scores, pairs)
    export(scores, pairs, trials, seed_table)
    print(OUT)


if __name__ == "__main__":
    main()
