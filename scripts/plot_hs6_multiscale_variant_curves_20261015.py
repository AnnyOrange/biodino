#!/usr/bin/env python3
"""Plot available HS6 5TB, 20TB, and 100TB variant curves in two scopes."""
from __future__ import annotations

import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FIG2 = ROOT / "plot/fig2"
BASE = FIG2 / "hs6_l5_5tb_selected29_gram_nogram_20260924"
OUT = FIG2 / "hs6_multiscale_variant_curves_20261015"
FAMILIES = ("classification", "regression", "retrieval", "clustering", "segmentation", "overall")
TITLES = {
    "classification": "Classification | Macro-F1",
    "regression": "Regression | Spearman",
    "retrieval": "Retrieval | mAP@5",
    "clustering": "Clustering | NMI",
    "segmentation": "Segmentation | mDice",
    "overall": "Overall | equal-family mean",
}
COLORS = {
    "no-GRAM": "#68737D", "GRAM": "#D19C33", "CLS w=1": "#1875B9",
    "CLS w=3": "#CC4F63", "Slow CLS EMA .9998": "#268D78",
    "20TB Route2": "#16807A", "20TB no-GRAM": "#343A40",
    "20TB no-GRAM (12 cls + 1 reg)": "#343A40",
    "CLS / intervention": "#D17B13", "Resampling": "#087E8B",
    "100TB": "#B23A48", "Distill lw2 (partial)": "#7B61A8",
}
MARKERS = {"no-GRAM": "o", "GRAM": "s", "CLS w=1": "^", "CLS w=3": "D",
           "Slow CLS EMA .9998": "P", "20TB Route2": "o", "20TB no-GRAM": "x",
    "CLS / intervention": "^", "Resampling": "v", "100TB": "D",
    "Distill lw2 (partial)": "X", "20TB no-GRAM (12 cls + 1 reg)": "x"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def add_series(store: dict, label: str, rows: list[dict], *, step="checkpoint", family="family", value="value") -> None:
    by_family = defaultdict(list)
    for row in rows:
        fam = row.get(family, row.get("task_family", ""))
        if fam == "five_family_mean":
            fam = "overall"
        if fam not in FAMILIES:
            continue
        try:
            x, y = int(float(row[step])), float(row[value])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(y):
            by_family[fam].append((x, y))
    for fam, points in by_family.items():
        store[label, fam] = sorted(points)


def load_5tb_selected29() -> dict:
    source = read_csv(BASE / "v2_update_20261008/selected29_curve.csv")
    rename = {"noGRAM": "no-GRAM", "GRAM": "GRAM", "global_cls": "CLS w=1",
              "global_cls_w3": "CLS w=3", "global_cls_slow2": "Slow CLS EMA .9998"}
    store = {}
    for model, label in rename.items():
        rows = [dict(r, model=label) for r in source if r["model"] == model]
        add_series(store, label, rows)
    return store


def load_5tb_v4() -> dict:
    files = [ROOT / "outputs/00_reports/deepcad_method_20260927/progress_20261008/hxw_cells.json",
             ROOT / "outputs/00_reports/deepcad_method_20260927/progress_20261008/lyx_cells.json",
             ROOT / "outputs/00_reports/deepcad_method_20260927/progress_20261008/hxw_nogram_tail_cells.json"]
    rename = {"noGRAM": "no-GRAM", "GRAM": "GRAM", "global_cls": "CLS w=1",
              "global_cls_w3": "CLS w=3", "global_cls_slow2": "Slow CLS EMA .9998"}
    records = defaultdict(list)
    metric_map = {"classification": "macro_f1", "regression": "spearman",
                  "retrieval": "map_at_5", "clustering": "nmi", "segmentation": "mDice"}
    for path in files:
        for row in json.loads(path.read_text()).get("rows", []):
            model = rename.get(row.get("model"))
            fam = row.get("family")
            if not model or fam not in metric_map or row.get("metric") != metric_map[fam]:
                continue
            records[model, int(row["checkpoint"]), fam].append(float(row["value"]))
    store = {}
    for (model, step, fam), values in records.items():
        store.setdefault((model, fam), []).append((step, float(np.mean(values))))
    for key in store:
        store[key].sort()
    for label in rename.values():
        fams = {fam for m, fam in store if m == label}
        by_step = defaultdict(dict)
        for fam in fams:
            for step, val in store[label, fam]:
                by_step[step][fam] = val
        store[label, "overall"] = sorted((step, float(np.mean(list(values.values()))))
                                         for step, values in by_step.items() if len(values) == 5)
    return store


def load_20tb_selected29() -> dict:
    path = FIG2 / "route2_20tb_v4_20261008/route2_20tb_vs_5tb_nogram_vs_1tb_hs6_selected29_with_100tb_ck7999_curve.csv"
    source = read_csv(path)
    store = {}
    mapping = {"5tb_no_gram": "5TB no-GRAM", "20tb_route2": "20TB Route2"}
    # Keep the 20TB comparison lines and the 100TB validated checkpoints on this page.
    for model, label in mapping.items():
        rows = [dict(r, family=r["family"], value=r["value"]) for r in source
                if r["model"] == model and str(r.get("complete", "")).lower() == "true"]
        add_series(store, label, rows)

    overlay = FIG2 / "route2_20tb_v4_20261008/route2_20tb_v4_cls_resampling_overlay_20261012_curve.csv"
    extra = read_csv(overlay)
    extra_labels = {"paired_noGRAM": "20TB no-GRAM", "fixed_cls_w1": "CLS / intervention",
                    "resampling_only": "Resampling"}
    for model, label in extra_labels.items():
        rows = [dict(r, family=r["family"], value=r["value"]) for r in extra if r["model"] == model]
        add_series(store, label, rows)
    # The partial distillation symbols use only available cells within the fixed selected-29 set.
    store.update(load_partial_distill())
    return store


def load_partial_distill() -> dict:
    selected = defaultdict(set)
    for row in read_csv(BASE / "selected_29_datasets.csv"):
        selected[row["family"]].add(row["dataset"])
    paths = list((ROOT / "outputs/02_eval_runs/v2_20tb_local_distill_20261014/cells").glob("*/summary.csv"))
    metric_map = {"classification": ("macro_f1",), "regression": ("spearman",),
                  "retrieval": ("map_at_5",),
                  "clustering": ("nmi",), "segmentation": ("mDice",)}
    scores = defaultdict(dict)
    for path in paths:
        for row in read_csv(path):
            model, ds = row.get("model", ""), row.get("dataset", "")
            match = re.search(r"_ck(\d+)$", model)
            if not match:
                continue
            step = int(match.group(1))
            task = row.get("task", "")
            families = ("retrieval", "clustering") if task == "retrieval_clustering" else (task,)
            for fam in families:
                metrics = metric_map.get(fam)
                if not metrics or ds not in selected[fam]:
                    continue
                raw = next((row.get(metric, "") for metric in metrics if row.get(metric, "")), "")
                if raw:
                    try:
                        scores[model, step, fam][ds] = float(raw)
                    except ValueError:
                        pass
    by_model_family = defaultdict(list)
    for (model, step, fam), values in scores.items():
        by_model_family[model, fam].append((step, float(np.mean(list(values.values())))))
    result = {}
    for (model, fam), points in by_model_family.items():
        result.setdefault(("Distill lw2 (partial)", fam), []).extend(points)
    for key in result:
        result[key].sort()
    return result


def load_20tb_v4() -> dict:
    path = ROOT / "outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/route2_20tb_v4_20261008/family_curve.csv"
    rows = read_csv(path)
    store = {}
    add_series(store, "20TB Route2", rows, family="family", value="value")
    paired = ROOT / "outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/20tb_route2_all_checkpoints_v4_20261012/paired_component_scores.csv"
    grouped = defaultdict(dict)
    metric_family = {"macro_f1": "classification", "spearman": "regression"}
    for row in read_csv(paired):
        if row.get("arm") != "noGRAM20tb" or row.get("status") != "VALID_COMPLETE":
            continue
        fam = metric_family.get(row.get("metric", ""))
        if not fam:
            continue
        grouped[int(row["checkpoint"]), fam][row["dataset"]] = float(row["value"])
    for fam in metric_family.values():
        steps = [step for step, family in grouped if family == fam]
        if not steps:
            continue
        common = set.intersection(*(set(grouped[step, fam]) for step in steps))
        for step in steps:
            values = [grouped[step, fam][dataset] for dataset in common]
            if values:
                store.setdefault(("20TB no-GRAM (12 cls + 1 reg)", fam), []).append((step, float(np.mean(values))))
    for key in list(store):
        store[key].sort()
    return store


def load_100tb_selected29() -> dict:
    path = FIG2 / "route2_20tb_v4_20261008/route2_20tb_vs_5tb_nogram_vs_1tb_hs6_selected29_with_100tb_ck7999_curve.csv"
    rows = [dict(r, family=r["family"], value=r["value"]) for r in read_csv(path)
            if r["model"] == "100tb_fullpool_every500" and str(r.get("complete", "")).lower() == "true"]
    store = {}
    add_series(store, "100TB", rows)
    return store


def load_100tb_v4() -> dict:
    # The only current validated 100TB summary is the selected-29 aggregation over v4 ID tasks.
    return load_100tb_selected29()


def draw_page(pdf: PdfPages, png_path: Path, scope: str, title: str, store: dict, note: str) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2), sharex=False)
    handles = {}
    for ax, fam in zip(axes.flat, FAMILIES):
        for (label, panel), points in store.items():
            if panel != fam or not points:
                continue
            xs, ys = zip(*points)
            is_sparse = len(points) < 6
            line, = ax.plot(xs, ys, color=COLORS.get(label, "#78838C"),
                            lw=1.65 if not is_sparse else 0,
                            marker=MARKERS.get(label, "o"), ms=4.0 if is_sparse else 2.8,
                            linestyle="-" if not is_sparse else "None", label=label, alpha=.92)
            handles[label] = line
        ax.set_title(TITLES[fam], fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Training checkpoint (optimizer updates)")
        ax.set_ylabel("Score")
        ax.grid(axis="y", color="#D9DEE3", lw=.7, alpha=.75)
        ax.grid(axis="x", color="#EDF0F2", lw=.5, alpha=.7)
        ax.ticklabel_format(axis="x", style="plain")
        ax.tick_params(axis="x", labelrotation=0)
    fig.suptitle(f"HS6-L {title} | {scope}", fontsize=16, fontweight="bold", y=.98)
    fig.text(.5, .94, note, ha="center", fontsize=9, color="#505B64")
    if handles:
        fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=min(5, len(handles)),
                   frameon=False, bbox_to_anchor=(.5, .025), fontsize=8.5)
    fig.text(.5, .005, "Validated data only. Missing or incomplete checkpoints are omitted; gaps are not interpolated.",
             ha="center", fontsize=8.5, color="#68747D")
    fig.subplots_adjust(left=.06, right=.985, top=.88, bottom=.13, hspace=.32, wspace=.24)
    pdf.savefig(fig, facecolor="white")
    fig.savefig(png_path, dpi=190, facecolor="white")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [
        ("5tb", "5TB training variants", load_5tb_v4, load_5tb_selected29,
         "v4 shared official-test data; 5 families use available common source rows.",
         "Fixed post hoc selected-29 datasets; no-GRAM, GRAM, CLS w=1, CLS w=3, Slow CLS EMA .9998."),
        ("20tb", "20TB training variants", load_20tb_v4, load_20tb_selected29,
         "Route2 uses selected-29 means; no-GRAM uses 12 shared classification datasets and 1 regression dataset. Not a direct score comparison.",
         "Selected-29 Route2 and paired interventions; distill lw2 marks use available selected datasets only."),
        ("100tb", "100TB training curve", load_100tb_v4, load_100tb_selected29,
         "Available V4 ID selected-29 summary; this is not a complete full-V4 aggregate.",
         "Fixed selected-29 aggregation; only checkpoints with complete validation are plotted."),
    ]
    for stem, title, v4_loader, selected_loader, v4_note, selected_note in jobs:
        with PdfPages(OUT / f"hs6_{stem}_curves.pdf") as pdf:
            draw_page(pdf, OUT / f"hs6_{stem}_v4.png", "v4", title, v4_loader(), v4_note)
            draw_page(pdf, OUT / f"hs6_{stem}_selected29.png", "selected 29 datasets", title,
                      selected_loader(), selected_note)
    manifest = {
        "created": "2026-10-15",
        "outputs": [f"hs6_{stem}_curves.pdf" for stem, *_ in jobs],
        "limitations": [
            "Available 5TB slow CLS branch is EMA .9998; no independent EMA .99 curve was found.",
            "20TB local distillation campaign has only partial evaluated task cells; incomplete selected-family means are omitted.",
            "100TB source currently has complete selected-29 validation at ck499 and ck7999 only.",
            "The 100TB v4 page uses selected-29 V4 ID aggregation and is not a complete full-V4 aggregate.",
            "20TB v4 Route2 and no-GRAM lines use different dataset aggregates; compare their shapes only, not absolute values.",
        ],
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(OUT)


if __name__ == "__main__":
    main()
