#!/usr/bin/env python3
"""Pin the displayed figure to the supplied 21-row, 13-model main table."""
import csv
import math
from decimal import Decimal
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/fm18_idtongji"
SOURCE = "figure_main_user_pinned_points.csv"
LONG_SOURCE = "figure_main_plot_ready.csv"
CLASSIFICATION = (
    "bbbc048-cellcycle", "bloodmnist", "breastmnist", "chammi-hpa-task1", "chammi-hpa-task2",
    "cyclops-protein-loc", "midog25-atypical", "organamnist", "organcmnist", "pneumoniamnist",
    "retinamnist", "chammi-cp-task1",
)
SEGMENTATION = ("cellpose", "livecell", "monuseg", "tissuenet")
MAPPED = (
    *(("分类", ds, "", "classification", "fixed", "", "balanced_accuracy") for ds in CLASSIFICATION),
    *(("语义分割 E20", ds, "", "segmentation", "fixed", "20", "mDice") for ds in SEGMENTATION),
    ("细胞核检测", "nucls_qc", "fold2-5 mean (seed0)", "nuclei_detection_segmentation",
     "fold2-5 mean (seed0)", "", "detection_f1_iou50"),
    ("框检测", "bccd", "", "box_detection", "fixed", "", "bbox_ap_50_95"),
    ("跟踪(CTC)", "ctc", "0", "cell_tracking", "0", "", "TRA"),
    ("回归", "bbbc013", "", "regression", "fixed", "", "r2"),
    ("回归", "conic-cell-count", "", "regression", "fixed", "", "r2"),
)
HEADER = ["family", "dataset", "fold_or_stage", "metric", "higher_is_better", "modality"]


def read(name):
    with (REPORT/name).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader), reader.fieldnames


def write(name, rows, fields=None):
    out = REPORT/name
    temp = out.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.chmod(0o664)
    temp.replace(out)


def number(value):
    return float(value) if value not in ("", None) else None


def close(a, b, tolerance=0.00005001):
    return a is not None and b is not None and math.isclose(a, b, rel_tol=0, abs_tol=tolerance)


def export():
    source, fields = read(SOURCE)
    models = fields[len(HEADER):]
    assert len(models) == 13 and len(source) == len(MAPPED)
    stats, _ = read(LONG_SOURCE)
    lookup = {(r["display_name"], r["task"], r["dataset"], r["fold"], r["budget"], r["metric"]): r for r in stats}
    wide_rows, point_rows, seed_rows, historical_pairs = [], [], [], []
    for (family, dataset, old_fold, task, fold, budget, metric), row in zip(MAPPED, source):
        display_dataset = "CHAMMI-CP (IID)" if dataset == "chammi-cp-task1" else dataset
        if (row["family"], row["dataset"], row["fold_or_stage"]) != (family, display_dataset, old_fold):
            raise ValueError(f"Unexpected pinned row for {family}/{dataset}/{old_fold}")
        if family == "回归" and row["metric"] != "r2":
            raise ValueError(f"Unexpected pinned regression metric: {row['metric']}")
        wide_rows.append(row)

        for model in models:
            record = lookup[(model, task, dataset, fold, budget, metric)]
            plot_value = number(row[model])
            reference_point = number(record["plot_mean"])
            seed_record = record
            if dataset == "nucls_qc":
                seed_record = lookup.get((model, task, dataset, "fold2-5 mean", budget, metric), record)
            seeds = {i: 100 * float(seed_record[f"seed{i}"]) for i in range(5)
                     if seed_record[f"seed{i}"] != ""}
            display_seeds = {i for i in range(5) if record[f"seed{i}"] != ""}
            sd = number(record["plot_std"])
            pair_p = record["p_two_sided_vs_l"]
            adjusted = record["p_holm_main11_vs_l"]
            basis = "table_score_unmatched"
            if plot_value is None:
                basis = "missing_in_main_table"
            elif close(plot_value, reference_point):
                if len(display_seeds) > 1:
                    basis = "seed_mean"
                elif display_seeds:
                    basis = f"seed{next(iter(display_seeds))}"
                else:
                    basis = "fixed_or_reported_point"
            elif any(close(plot_value,v) for v in seeds.values()):
                basis = f"seed{next(i for i,v in seeds.items() if close(plot_value,v))}"
            elif sd is None and not pair_p and close(plot_value,reference_point,0.00500001):
                basis = "pinned_table_point_source_rounded"
            comparable = close(plot_value, reference_point)
            fixed_probe = task in {"classification", "regression", "retrieval"}
            if fixed_probe:
                n_available = n_display = "N/A"
                n_points = int(plot_value is not None)
                repetition_basis = "fixed_split_deterministic_probe"
            else:
                n_available = len(seeds)
                n_display = len(display_seeds) if basis == "seed_mean" else int(bool(display_seeds) or basis.startswith("seed"))
                n_points = len(seeds)
                repetition_basis = "randomized_downstream_fits" if seeds else "missing"
            meta = dict(family=family,dataset=row["dataset"],dataset_id=dataset,
                        fold_or_stage=old_fold,metric=metric,higher_is_better=row["higher_is_better"],
                        modality=row["modality"],model=record["model"],display_name=model)
            bootstrap = comparable and record["std_type"] == "test_bootstrap_SD"
            seed_sd = comparable and record["std_type"].startswith("downstream_")
            point_rows.append(dict(**meta,plot_mean=plot_value,display_point_basis=basis,
                                   test_bootstrap_sd_pp=sd if bootstrap else None,
                                   test_bootstrap_ci95_low_pp=(number(record["ci_low"])*100
                                                               if bootstrap and record["ci_low"] else None),
                                   test_bootstrap_ci95_high_pp=(number(record["ci_high"])*100
                                                                if bootstrap and record["ci_high"] else None),
                                   test_bootstrap_replicates=2000 if bootstrap else None,
                                   downstream_seed_sd_pp=sd if seed_sd else None,
                                   plot_error_bar_basis=record["std_type"] if sd is not None and comparable else "",
                                   repetition_basis=repetition_basis,n_observed_points=n_points,
                                   n_seeds_available=n_available,n_seeds_used_in_plot_mean=n_display,
                                   **{f"plot_seed{i}":seeds.get(i) for i in range(5)},
                                   available_seed_mean=mean(seeds.values()) if seeds else None,
                                   available_seed_std=stdev(seeds.values()) if len(seeds)>1 else None,
                                   p_two_sided_vs_biodino7b_ld094=None,
                                   p_two_sided_vs_biodino7b_ld098=None,
                                   p_value_status="missing_aligned_test_predictions_for_biodino7b_comparison",
                                   statistics_source=record["source"],
                                   seed_points_source=seed_record["source"] if seeds else "",main_table_source=SOURCE))
            for seed, value in sorted(seeds.items()):
                seed_rows.append(dict(**meta,seed=seed,value_pp=value,
                                      used_in_display_point=basis in (f"seed{seed}", "seed_mean") or
                                      (basis=="pinned_table_point_source_rounded" and seed in display_seeds),
                                      source=seed_record["source"]))
            if comparable and pair_p:
                historical_pairs.append(dict(**meta,candidate_model=record["p_reference_model"],reference_model=record["model"],
                                             difference_candidate_minus_reference=record["difference_l_minus_model"],
                                             p_two_sided=pair_p,p_holm_main11=adjusted,
                                             test_scope="historical_exploratory_l79543_comparison",
                                             source=record["p_source"]))
        if (family,dataset) in {("分类",CLASSIFICATION[-1]),("语义分割 E20",SEGMENTATION[-1])}:
            panel = [v for v in wide_rows if v["family"] == family]
            length = len(panel)
            values = {m: str(sum(Decimal(v[m]) for v in panel)/length) for m in models}
            wide_rows.append(dict(family=family,dataset=f"{length} 项等权均值",fold_or_stage="",metric=row["metric"],
                                  higher_is_better="True",modality="",**values))
    write("figure_main_requested_wide.csv", wide_rows, HEADER + models)
    write("figure_main_requested_plot_ready.csv", point_rows)
    write("figure_main_downstream_seed_points.csv", seed_rows)
    write("figure_main_l79543_historical_comparisons.csv", historical_pairs)
    return wide_rows, point_rows


if __name__ == "__main__":
    wide, points = export()
    mismatched = [r for r in points if r["display_point_basis"]=="table_score_unmatched"]
    print(f"{len(wide)} display rows including two macro-mean rows; {len(points)} model points; "
          f"{sum(bool(r['plot_error_bar_basis']) for r in points)} matched error bars; "
          "BioDINO-7B p values require paired prediction artifacts")
    for r in mismatched:
        print("Pinned score without matching current summary", r["display_name"], r["dataset_id"], r["plot_mean"])
