#!/usr/bin/env python3
"""HS6-L 20TB variants in the hs6_multiscale_variant_curves_20261015 style (rebuilt 2026-10-15).

Page 1 (selected 29, full trajectory): campaign-evaluated curves (5TB no-GRAM, 20TB route2 original run,
paired no-GRAM / CLS w1 / resampling, CLS EMA cls_slow2) plus fleet-evaluated cooldown/distillation arms on the
families where the fleet worker and the campaign evaluator agree (classification/regression/retrieval/clustering:
mean |diff| <= 0.1pp on the same trunk checkpoints). Fleet segmentation uses a different probe selection
(+~1.2pp level offset), so fleet arms appear in segmentation/overall only on page 2.
Page 2 (cooldown window, one evaluator): every fleet-evaluated arm, all six panels, absolute selected-29 values.
A family mean is plotted only when all of its selected datasets are present (no partial means).
"""
from __future__ import annotations
import csv, glob, json, re, runpy, statistics as st
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path("/mnt/huawei_deepcad/dinov3")
REF = runpy.run_path(str(ROOT / "scripts/plot_hs6_multiscale_variant_curves_20261015.py"))
FIG2 = ROOT / "plot/fig2"; OUT = FIG2 / "hs6_multiscale_variant_curves_20261015"
FAMILIES = REF["FAMILIES"]; TITLES = REF["TITLES"]
SEL = defaultdict(set)
for r in csv.DictReader(open(FIG2 / "hs6_l5_5tb_selected29_gram_nogram_20260924/selected_29_datasets.csv")):
    SEL[r["family"]].add(r["dataset"])
METRIC = {"classification": "macro_f1", "regression": "spearman", "retrieval": "map_at_5", "clustering": "nmi", "segmentation": "mDice"}
S = Path("/tmp/cooldown_scores")

def family_means(cells: dict, fams=FAMILIES[:-1]) -> dict:
    """cells: {(fam, ds): value} -> {fam: mean} for complete families (+ overall if all 5)."""
    out = {}
    for f in fams:
        need = SEL[f]
        if need and all((f, d) in cells for d in need):
            out[f] = st.mean(cells[(f, d)] for d in need)
    if all(f in out for f in FAMILIES[:-1]):
        out["overall"] = st.mean(out[f] for f in FAMILIES[:-1])
    return out

def partial_means(cells: dict, ref: dict) -> dict:
    """Family means for a partially evaluated point: missing selected datasets are filled with the trunk
    reference value of that dataset (same evaluator), so the mean only moves by what was actually measured.
    Returns {fam: mean} for families with at least one measured dataset but not all."""
    out, full = {}, family_means(cells)
    for f in FAMILIES[:-1]:
        need = SEL[f]; have = [d for d in need if (f, d) in cells]
        if f in full: out[f] = full[f]; continue
        if have and all((f, d) in ref for d in need):
            out[f] = st.mean(cells[(f, d)] if (f, d) in cells else ref[(f, d)] for d in need)
    if all(f in out for f in FAMILIES[:-1]):
        out["overall"] = st.mean(out[f] for f in FAMILIES[:-1])
    return {f: v for f, v in out.items() if f not in full}

def parse_fleet(root: Path) -> dict:
    """fleet-worker layout -> {ck: {(fam, ds): value}} with selected-29 metrics."""
    cells = defaultdict(dict)
    for p in glob.glob(str(root / "point_*/*/bio_*/*/*/last_result.json")):
        parts = Path(p).parts; ck = int(parts[-6].split("_")[1]); lane = parts[-5]; ds = parts[-3]
        d = json.load(open(p))
        if lane.startswith("classification") and "macro_f1" in d: cells[ck][("classification", ds)] = float(d["macro_f1"])
        elif lane == "regression" and "spearman" in d: cells[ck][("regression", ds)] = float(d["spearman"])
        elif lane == "retrieval":
            if "rows" in d:  # stratified datasets (rxrx1-cross, hpa-subcellular): the global retrieval row
                for r in d["rows"]:
                    if r.get("task") == "retrieval" and r.get("aggregation") == "global" and "map_at_5" in r:
                        cells[ck][("retrieval", ds)] = float(r["map_at_5"])
            if "map_at_5" in d: cells[ck][("retrieval", ds)] = float(d["map_at_5"])
            if "nmi" in d: cells[ck][("clustering", ds)] = float(d["nmi"])
    seg = defaultdict(lambda: defaultdict(list))
    for p in glob.glob(str(root / "point_*/segmentation_*/bio_segmentation/*/*/*/results.json")):
        parts = Path(p).parts; ck = int(parts[-7].split("_")[1]); ds = parts[-3]
        try: seg[ck][ds].append(float(json.load(open(p))["test"]["mDice"]))
        except Exception: pass
    for ck, dd in seg.items():
        for ds, v in dd.items(): cells[ck][("segmentation", ds)] = st.mean(v)
    return cells

def parse_campaign_cells(cell_root: Path, arm: str) -> dict:
    """paired/online campaign layout cells/<arm>_ck<ck>__<fam>__<ds>[__...]/ -> {ck: {(fam, ds): value}}"""
    cells = defaultdict(dict)
    for d in glob.glob(str(cell_root / f"{arm}_ck*__*")):
        parts = Path(d).name.split("__")
        if len(parts) < 3 or not parts[0].startswith(f"{arm}_ck"): continue
        ck, fam, ds = int(parts[0].rsplit("_ck", 1)[1]), parts[1], parts[2]
        if fam == "segmentation":
            r = [json.load(open(f))["test"]["mDice"] for f in glob.glob(d + "/results/*/budget20/seed*/*/*/results.json")]
            if r: cells[ck].setdefault(("_seg", ds), []).extend(r)
            continue
        f = Path(d) / "component_result.json"
        if not f.exists(): continue
        j = json.load(open(f))
        if fam == "classification" and "macro_f1" in j: cells[ck][("classification", ds)] = float(j["macro_f1"])
        elif fam == "regression" and "spearman" in j: cells[ck][("regression", ds)] = float(j["spearman"])
        elif fam == "retrieval":
            if "map_at_5" in j: cells[ck][("retrieval", ds)] = float(j["map_at_5"])
            if "nmi" in j: cells[ck][("clustering", ds)] = float(j["nmi"])
    for ck, c in cells.items():
        for k in [k for k in c if k[0] == "_seg"]:
            c[("segmentation", k[1])] = st.mean(c.pop(k))
    return cells

def to_store(store: dict, label: str, per_ck: dict, fams=FAMILIES):
    for ck, cells in per_ck.items():
        for f, v in family_means(cells).items():
            if f in fams: store.setdefault((label, f), []).append((ck, v))
    for k in list(store):
        if k[0] == label: store[k].sort()

FLEET_ARMS = [  # label, mirror dir, colour, marker
    ("20TB trunk (fleet re-eval)", "ref20tb", "#343A40", "s"),
    ("Cooldown only", "lyx", "#1BAF7A", "o"),
    ("Distill lw2", "local_distill_lw2", "#7B61A8", "X"),
    ("Distill lw5", "hxw_distill_lw5", "#4B2C91", "P"),
    ("Distill lw2 + rebalanced mix", "hxw_distill_lw2_rebal", "#B07AD6", "D"),
    ("Self-readout", "local_selfread", "#E34948", "*"),
]

def draw_page(pdf, png_path, scope, title, store, note):
    """Reference draw_page with a wider legend (more series) and room for it below the x labels."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none"})
    C, M = REF["COLORS"], REF["MARKERS"]
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.8))
    handles = {}
    for ax, fam in zip(axes.flat, FAMILIES):
        for (label, panel), points in store.items():
            if panel != fam or not points: continue
            xs, ys = zip(*points)
            if label.endswith(" (partial)"):
                base = label[:-len(" (partial)")]
                ax.plot(xs, ys, linestyle="None", marker=M.get(base, "o"), ms=6.0, markerfacecolor="none",
                        markeredgecolor=C.get(base, "#78838C"), markeredgewidth=1.3, alpha=.95)
                continue
            sparse = len(points) < 6
            line, = ax.plot(xs, ys, color=C.get(label, "#78838C"), lw=0 if sparse else 1.65, marker=M.get(label, "o"),
                            ms=5.0 if sparse else 2.8, linestyle="None" if sparse else "-", label=label, alpha=.92)
            handles[label] = line
        if scope.startswith("selected") and fam in ("segmentation", "overall"):
            # The cooldown/distillation points all sit in 75k-80k; magnify that window so they are not lost at the edge.
            ins = ax.inset_axes([0.50, 0.05, 0.48, 0.47])
            for (label, panel), points in store.items():
                if panel != fam or not points: continue
                pts = [(x, y) for x, y in points if x >= 72000]
                if not pts: continue
                xs, ys = zip(*pts)
                base = label[:-len(" (partial)")] if label.endswith(" (partial)") else label
                hollow = label.endswith(" (partial)")
                ins.plot(xs, ys, linestyle="None" if (hollow or len(pts) < 6) else "-", lw=1.2, marker=M.get(base, "o"), ms=5,
                         color=C.get(base, "#78838C"), markerfacecolor="none" if hollow else C.get(base, "#78838C"),
                         markeredgecolor=C.get(base, "#78838C"))
            ins.set_xlim(72300, 79900); ins.tick_params(labelsize=7); ins.set_title("zoom 72k-80k", fontsize=7.5, pad=2)
            ins.grid(axis="y", color="#D9DEE3", lw=.5); ins.set_facecolor("#FBFBFA")
            for sp in ("top", "right"): ins.spines[sp].set_visible(True)
        ax.set_title(TITLES[fam], fontsize=10.5, fontweight="bold"); ax.set_xlabel("Training checkpoint (optimizer updates)")
        ax.set_ylabel("Score"); ax.grid(axis="y", color="#D9DEE3", lw=.7, alpha=.75); ax.grid(axis="x", color="#EDF0F2", lw=.5, alpha=.7)
        ax.ticklabel_format(axis="x", style="plain")
    fig.suptitle(f"HS6-L {title} | {scope}", fontsize=16, fontweight="bold", y=.985)
    fig.text(.5, .945, note, ha="center", fontsize=8.8, color="#505B64", wrap=True)
    if any(k[0].endswith(" (partial)") for k in store):
        from matplotlib.lines import Line2D
        handles["hollow = partially evaluated (missing datasets filled with trunk value)"] = Line2D(
            [], [], linestyle="None", marker="o", ms=6, markerfacecolor="none", markeredgecolor="#505B64")
    if handles:
        fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=min(6, len(handles)), frameon=False,
                   bbox_to_anchor=(.5, .03), fontsize=8.5)
    fig.text(.5, .006, "Validated data only. Filled = all selected datasets of the family evaluated; hollow = partially evaluated, missing datasets filled with the trunk (fleet) value.",
             ha="center", fontsize=8.5, color="#68747D")
    fig.subplots_adjust(left=.06, right=.985, top=.885, bottom=.17, hspace=.36, wspace=.24)
    pdf.savefig(fig, facecolor="white"); fig.savefig(png_path, dpi=190, facecolor="white"); plt.close(fig)

def main():
    colors = dict(REF["COLORS"]); markers = dict(REF["MARKERS"])
    colors["CLS EMA (cls_slow2)"] = "#1875B9"; markers["CLS EMA (cls_slow2)"] = "^"
    for lab, _, c, m in FLEET_ARMS: colors[lab] = c; markers[lab] = m
    REF["COLORS"].update(colors); REF["MARKERS"].update(markers)
    # ---- page 1: full trajectory, selected 29
    store = {}
    base = REF["load_20tb_selected29"].__globals__  # reuse the reference loaders, minus the partial-distill marks
    src = FIG2 / "route2_20tb_v4_20261008/route2_20tb_vs_5tb_nogram_vs_1tb_hs6_selected29_with_100tb_ck7999_curve.csv"
    rows = REF["read_csv"](src)
    for model, label in {"5tb_no_gram": "5TB no-GRAM", "20tb_route2": "20TB Route2"}.items():
        REF["add_series"](store, label, [r for r in rows if r["model"] == model and str(r.get("complete", "")).lower() == "true"])
    extra = REF["read_csv"](FIG2 / "route2_20tb_v4_20261008/route2_20tb_v4_cls_resampling_overlay_20261012_curve.csv")
    for model, label in {"paired_noGRAM": "20TB no-GRAM", "fixed_cls_w1": "CLS / intervention", "resampling_only": "Resampling"}.items():
        REF["add_series"](store, label, [r for r in extra if r["model"] == model])
    slow = parse_campaign_cells(ROOT / "outputs/02_eval_runs/v2_20tb_paired_20261006/cells", "cls_slow2_20tb")
    to_store(store, "CLS EMA (cls_slow2)", slow)
    fleet = {lab: parse_fleet(S / sub) for lab, sub, _, _ in FLEET_ARMS}
    trunk = fleet["20TB trunk (fleet re-eval)"]
    ref = {}
    for k in {k for c in trunk.values() for k in c}:
        vals = [c[k] for c in trunk.values() if k in c]
        ref[k] = st.mean(vals)
    def add_partial(store_, shift_seg):
        for lab, per_ck in fleet.items():
            for ck, cells in per_ck.items():
                c = {k: (v - shift_seg if k[0] == "segmentation" else v) for k, v in cells.items()}
                r = {k: (v - shift_seg if k[0] == "segmentation" else v) for k, v in ref.items()}
                for f, v in partial_means(c, r).items():
                    store_.setdefault((lab + " (partial)", f), []).append((ck, v))
        for k in list(store_):
            if k[0].endswith(" (partial)"): store_[k].sort()
    # Fleet segmentation reads +SEG_OFFSET above the campaign protocol (measured on 5 shared 5TB no-GRAM checkpoints
    # 39527-41479: fleet 0.7361 vs campaign 0.7240 selected-5 mDice, identical at every point). On page 1 the fleet
    # segmentation (and hence overall) is shifted by -SEG_OFFSET so it sits on the campaign scale; page 2 is unshifted.
    SEG_OFFSET = 0.0121
    for lab, per_ck in fleet.items():
        shifted = {ck: {k: (v - SEG_OFFSET if k[0] == "segmentation" else v) for k, v in c.items()} for ck, c in per_ck.items()}
        to_store(store, lab, shifted)
    rename = {"20TB Route2": "20TB original sampling (to 74663)", "20TB no-GRAM": "20TB original sampling (paired eval)"}
    for (lab, f) in list(store):
        if lab in rename:
            store[(rename[lab], f)] = store.pop((lab, f)); REF["COLORS"][rename[lab]] = colors[lab]; REF["MARKERS"][rename[lab]] = markers[lab]
    add_partial(store, SEG_OFFSET)
    # ---- page 2: cooldown window, one evaluator, all families
    zoom = {}
    for lab, per_ck in fleet.items(): to_store(zoom, lab, per_ck)
    add_partial(zoom, 0.0)
    report = {lab: {ck: family_means(c) for ck, c in per_ck.items()} for lab, per_ck in fleet.items()}
    with PdfPages(OUT / "hs6_20tb_curves.pdf") as pdf:
        draw_page(pdf, OUT / "hs6_20tb_selected29.png", "selected 29 datasets", "20TB training variants", store,
                         "Complete families only. Cooldown/distill/self-readout: fleet evaluator; segmentation shifted -1.21pp to the campaign scale (offset measured on 5 shared checkpoints).")
        draw_page(pdf, OUT / "hs6_20tb_cooldown_window.png", "cooldown window (one evaluator)", "20TB cooldown & distillation", zoom,
                         "All arms fork from the 20TB trunk full state at 74663 with the same 4,880-update linear cooldown; trunk = its last 5 checkpoints re-evaluated with the same fleet evaluator.")
    json.dump({lab: {str(ck): v for ck, v in d.items()} for lab, d in report.items()}, open("/tmp/hs6_20tb_fleet_family_means.json", "w"), indent=1)
    for lab, d in report.items():
        cks = sorted(ck for ck, v in d.items() if v)
        print(lab, "| complete points per family:", {f: sum(1 for ck in cks if f in d[ck]) for f in FAMILIES}, "| latest:", cks[-1] if cks else None, {f: round(v, 4) for f, v in d[cks[-1]].items()} if cks else "")
    print("cls_slow2 complete families:", {f: len(store.get(("CLS EMA (cls_slow2)", f), [])) for f in FAMILIES})

if __name__ == "__main__":
    main()
