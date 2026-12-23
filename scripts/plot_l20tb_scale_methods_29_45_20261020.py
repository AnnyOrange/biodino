#!/usr/bin/env python3
"""Plot 1/5/20TB L evidence while keeping selected-29 and screening-45 separate."""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
FIG2 = ROOT / "plot/fig2/hs6_l5_5tb_selected29_gram_nogram_20260924"
REPORT = ROOT / "outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924"
CURRENT = ROOT / "outputs/00_reports/20tb_l_methods_202610/l20tb_domain_7b_baseline_20261018"
PLOT_OUT = FIG2
REPORT_OUT = REPORT
REPORT_STEM = "l20tb_scale_methods_29_45_20261020"
FAMILIES = ("classification", "regression", "retrieval", "clustering", "segmentation")
NAMES = {"overall": "五任务族等权均值", "classification": "分类", "regression": "回归",
         "retrieval": "检索", "clustering": "聚类", "segmentation": "分割"}
SOURCES = {
    "one_tb": FIG2 / "hs6_selected29_1tb_5tb_100tb_validated_20261019_curve.csv",
    "five_tb": FIG2 / "v2_update_20261008/selected29_curve.csv",
    "twenty_tb_nogram": REPORT / "route2_20tb_v4_20261008/family_curve.csv",
    "selected29_retest": CURRENT / "selected29_curves_20261019/summary.json",
    "screening45": CURRENT / "curves_20261019/curve_points.csv",
    "screening45_ref": CURRENT / "curves_20261019/local_snapshot.json",
}
STYLE = {
    "1TB HS6-L": ("#305c89", "o", "-"),
    "5TB no-GRAM": ("#687484", "o", "-"),
    "5TB GRAM": ("#8c97a2", "s", "--"),
    "5TB CLS w=3": ("#a25537", "D", "-"),
    "5TB CLS w=3 retest": ("#a25537", "*", ""),
    "20TB no-GRAM": ("#007f78", "o", "-"),
    "20TB lw2 distill": ("#bd6628", "s", "-"),
    "20TB lw5 distill": ("#b27b19", "D", "-"),
    "20TB domain routing": ("#a04581", "^", "-"),
    "20TB bio residual": ("#458c43", "P", "-"),
    "20TB rebalanced lw2": ("#8e4b71", "v", "-"),
    "20TB cooldown": ("#939aa4", "x", "-"),
    "20TB from47823 lw5": ("#4d6c9d", "h", "-"),
    "20TB self-readout": ("#646b79", "+", "-"),
    "20TB SCV": ("#826e5d", "1", "-"),
}


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def add(rows, protocol, arm, step, family, score, source):
    rows.append(dict(protocol=protocol, arm=arm, checkpoint=int(step), family=family,
                     score=float(score), source=str(source.relative_to(ROOT))))


def complete_steps(items, arm_key, arm, ready):
    return {item["checkpoint"] for item in items if item[arm_key] == arm
            and item["family"] == "overall" and ready(item)}


def load_29():
    rows = []
    source = SOURCES["one_tb"]
    items = read_csv(source)
    steps = complete_steps(items, "model", "1tb_hs6", lambda item: item["complete"] == "True" and bool(item["value"]))
    for item in items:
        if item["model"] == "1tb_hs6" and item["checkpoint"] in steps and item["complete"] == "True" and item["value"]:
            add(rows, "selected29", "1TB HS6-L", item["checkpoint"], item["family"], item["value"], source)
    source = SOURCES["five_tb"]
    model_names = {"noGRAM": "5TB no-GRAM", "GRAM": "5TB GRAM", "global_cls_w3": "5TB CLS w=3"}
    items = read_csv(source)
    steps = {model: complete_steps(items, "model", model, lambda item: item["n"] == item["required"] and bool(item["value"]))
             for model in model_names}
    for item in items:
        if item["model"] in model_names and item["checkpoint"] in steps[item["model"]] and item["n"] == item["required"] and item["value"]:
            add(rows, "selected29", model_names[item["model"]], item["checkpoint"], item["family"], item["value"], source)
    source = SOURCES["twenty_tb_nogram"]
    items = read_csv(source)
    steps = {item["checkpoint"] for item in items if item["family"] == "overall" and item["complete"] == "True" and item["value"]}
    for item in items:
        if item["checkpoint"] in steps and item["complete"] == "True" and item["value"]:
            add(rows, "selected29", "20TB no-GRAM", item["checkpoint"], item["family"], item["value"], source)
    source = SOURCES["selected29_retest"]
    names = {"5tb_global_cls_w3": "5TB CLS w=3 retest", "20tb_distill_lw5": "20TB lw5 distill",
             "l20tb_domain": "20TB domain routing", "l20tb_complement_bio5tb": "20TB bio residual"}
    for item in json.loads(source.read_text())["points"]:
        if not item["complete"] or item["arm"] not in names:
            continue
        for family in ("overall", *FAMILIES):
            if item[family] is not None:
                add(rows, "selected29", names[item["arm"]], item["checkpoint"], family, item[family], source)
    return rows


def load_45():
    rows = []
    source = SOURCES["screening45"]
    names = {"nogram_main": "20TB no-GRAM", "20tb_distill_lw2": "20TB lw2 distill",
             "20tb_distill_lw5": "20TB lw5 distill", "l20tb_domain": "20TB domain routing",
             "l20tb_complement_bio5tb": "20TB bio residual",
             "l20tb_rebal_resumed20261018": "20TB rebalanced lw2",
             "20tb_cooldown": "20TB cooldown", "20tb_from47823_lw5": "20TB from47823 lw5",
             "20tb_selfread": "20TB self-readout", "20tb_scv_p05": "20TB SCV"}
    for item in read_csv(source):
        if item["arm"] not in names or item["complete"] != "True" or not item["five_family"]:
            continue
        for family, key in (("overall", "five_family"), ("without_clustering", "four_family"),
                            *((family, family) for family in FAMILIES)):
            if item[key]:
                # The source stores percentage-point differences from the same 5TB reference.
                add(rows, "screening45_delta_pp", names[item["arm"]], item["checkpoint"], family, item[key], source)
    ref = json.loads(SOURCES["screening45_ref"].read_text())["arms"]["5tb_peak19519"]["scores"]["19519"]
    grouped = defaultdict(list)
    for key, value in ref.items():
        grouped[key.split("/", 1)[0]].append(float(value))
    baseline = sum(sum(grouped[family]) / len(grouped[family]) for family in FAMILIES) / len(FAMILIES) * 100
    if sorted(len(grouped[f]) for f in FAMILIES) != [4, 4, 4, 8, 25]:
        raise ValueError("45-item reference inventory changed")
    return rows, baseline


def setup():
    font = Path("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = ["DejaVu Sans", "Droid Sans Fallback"]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#bcc4ca", "axes.labelcolor": "#33414d",
                         "text.color": "#24313b", "figure.facecolor": "white", "savefig.facecolor": "white",
                         "axes.unicode_minus": False, "pdf.fonttype": 42})


def points(rows, arm, family):
    return sorted((r for r in rows if r["arm"] == arm and r["family"] == family),
                  key=lambda r: r["checkpoint"])


def line(ax, rows, arm, family, factor=100, label=None, size=4):
    data = points(rows, arm, family)
    if not data:
        return
    color, marker, style = STYLE[arm]
    x = [r["checkpoint"] for r in data]
    y = [r["score"] * factor for r in data]
    ax.plot(x, y, color=color, linestyle=style or "None", linewidth=1.85,
            marker=marker if len(data) <= 12 else None, markersize=size,
            label=label or arm, zorder=3)
    if len(data) == 1:
        ax.scatter(x, y, color=color, marker=marker, s=90, zorder=5)


def axis(ax, ylabel, xmax=82000):
    ax.grid(axis="y", color="#e1e6e8", linewidth=.8)
    ax.set_axisbelow(True)
    ax.set_xlim(0, xmax)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value/1000:.0f}k"))
    ax.set_xlabel("优化步数")
    ax.set_ylabel(ylabel)


def save(fig, stem):
    for suffix, options in (("png", {"dpi": 165}), ("svg", {}), ("pdf", {})):
        fig.savefig(PLOT_OUT / f"{stem}.{suffix}", bbox_inches="tight", **options)
    plt.close(fig)


def scale_29(rows):
    fig, (ax, bars) = plt.subplots(1, 2, figsize=(15.5, 5.8), gridspec_kw={"width_ratios": [2.6, 1]})
    for arm in ("1TB HS6-L", "5TB no-GRAM", "5TB CLS w=3", "20TB no-GRAM"):
        line(ax, rows, arm, "overall")
    for arm in ("5TB CLS w=3 retest", "20TB lw5 distill"):
        line(ax, rows, arm, "overall")
    axis(ax, "五任务族平均分")
    ax.set_title("训练轨迹与已复测的强方法", loc="left", fontsize=12)
    ax.legend(loc="lower right", ncol=2, fontsize=9, frameon=False)
    winners = [("1TB", max(points(rows, "1TB HS6-L", "overall"), key=lambda r: r["score"])),
               ("5TB", max((r for r in rows if r["arm"].startswith("5TB") and r["family"] == "overall"), key=lambda r: r["score"])),
               ("20TB", max((r for r in rows if r["arm"].startswith("20TB") and r["family"] == "overall"), key=lambda r: r["score"]))]
    colors = [STYLE[r["arm"]][0] for _, r in winners]
    bars.bar([s for s, _ in winners], [100 * r["score"] for _, r in winners], color=colors, width=.55)
    for index, (_, row) in enumerate(winners):
        bars.text(index, 100 * row["score"] + .09, f"{100*row['score']:.2f}",
                  ha="center", va="bottom", fontsize=11, weight="bold")
        detail = {"1TB": "HS6-L", "5TB": "CLS w=3", "20TB": "lw5蒸馏"}[winners[index][0]]
        bars.text(index, 70.35, f"{detail}\n{row['checkpoint']}步", ha="center", va="bottom",
                  fontsize=9, color="white", weight="bold")
    bars.set_ylim(70, 78.6)
    bars.set_ylabel("五任务族平均分")
    bars.set_title("已收录完整点的各规模最高分", loc="left", fontsize=12)
    bars.grid(axis="y", color="#e1e6e8", linewidth=.8)
    bars.set_axisbelow(True)
    fig.suptitle("固定 29 项：1TB / 5TB / 20TB L", x=.06, ha="left", fontsize=17, weight="bold")
    fig.text(.06, .015, "16分类 + 2回归 + 4检索 + 2聚类 + 5分割；5族等权。事后选定 test 子集，历史 v3 / v4 与新复测来源分开标注。", fontsize=9)
    fig.subplots_adjust(left=.06, right=.985, top=.84, bottom=.20, wspace=.27)
    save(fig, "selected29_scale_best")
    return winners


def methods_29(rows):
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9))
    methods = ("20TB no-GRAM", "20TB lw5 distill", "20TB domain routing", "20TB bio residual")
    for ax, family in zip(axes.flat, ("overall", *FAMILIES)):
        for arm in methods:
            line(ax, rows, arm, family)
        axis(ax, "分数")
        ax.set_title(NAMES[family], loc="left", fontsize=12)
        if family == "overall":
            ax.axhline(next(r["score"] for r in rows if r["arm"] == "5TB CLS w=3 retest" and r["family"] == family) * 100,
                       color=STYLE["5TB CLS w=3"][0], linestyle=":", linewidth=1.3, label="强 5TB 复测")
            ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.suptitle("固定 29 项：20TB L 方法对比", x=.06, ha="left", fontsize=17, weight="bold")
    fig.text(.06, .02, "只有完整 29 项的 checkpoint 才进入图。互补残差暂无该口径完整点；单个蒸馏终点只画点，不外推曲线。", fontsize=9)
    fig.subplots_adjust(left=.06, right=.985, top=.90, bottom=.10, wspace=.28, hspace=.38)
    save(fig, "selected29_20tb_methods")


def scale_45(rows, baseline):
    fig, (ax, bars) = plt.subplots(1, 2, figsize=(15.5, 5.8), gridspec_kw={"width_ratios": [2.6, 1]})
    ax.axhline(baseline, color="#66717d", linestyle=":", linewidth=1.6, label="强 5TB / 19519，同口径")
    for arm in ("20TB no-GRAM", "20TB lw2 distill", "20TB lw5 distill"):
        data = points(rows, arm, "overall")
        if not data:
            continue
        color, marker, style = STYLE[arm]
        ax.plot([r["checkpoint"] for r in data], [baseline + r["score"] for r in data],
                color=color, marker=marker if len(data) <= 12 else None, markersize=4,
                linestyle=":" if arm == "20TB no-GRAM" else style, linewidth=1.85, label=arm)
    axis(ax, "五任务族平均分")
    ax.set_ylim(80.5, 85.6)
    ax.set_title("同口径 5TB 参考与 20TB 训练轨迹", loc="left", fontsize=12)
    ax.legend(loc="lower right", fontsize=9, frameon=False)
    ax.text(.025, .96, "1TB：没有完整同口径 E50 点", transform=ax.transAxes,
            va="top", fontsize=10, color="#53616b")
    candidates = [r for r in rows if r["family"] == "overall" and r["arm"].startswith("20TB")]
    best = max(candidates, key=lambda r: r["score"])
    values = [baseline, baseline + best["score"]]
    bars.bar(["强 5TB", "20TB 最高单点"], values, color=["#66717d", STYLE[best["arm"]][0]], width=.55)
    for index, value in enumerate(values):
        bars.text(index, value + .08, f"{value:.2f}", ha="center", fontsize=11)
    bars.text(1, 81.0, f"{best['arm']}\n{best['checkpoint']} 步", ha="center", fontsize=9)
    bars.set_ylim(80.5, 86)
    bars.set_ylabel("五任务族平均分")
    bars.set_title("可比完整点", loc="left", fontsize=12)
    fig.suptitle("历史 45 项筛选：5TB / 20TB L", x=.06, ha="left", fontsize=17, weight="bold")
    fig.text(.06, .015, "25分类 + 4回归 + 4检索 + 4聚类 + 8分割，分割 E50 单种子；1TB 旧归档不是这套口径，不生成虚假比较点。", fontsize=9)
    fig.subplots_adjust(left=.06, right=.985, top=.84, bottom=.20, wspace=.27)
    save(fig, "screening45_scale_best")
    return best


def methods_45(rows):
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.9))
    arms = ("20TB no-GRAM", "20TB lw2 distill", "20TB lw5 distill",
            "20TB rebalanced lw2", "20TB from47823 lw5", "20TB domain routing",
            "20TB bio residual", "20TB cooldown", "20TB self-readout", "20TB SCV")
    for ax, family, title in zip(axes, ("overall", "without_clustering"),
                                 ("五任务族", "去聚类的四任务族")):
        ax.axhline(0, color="#66717d", linestyle=":", linewidth=1.4, label="强 5TB / 19519")
        for arm in arms:
            if arm == "20TB no-GRAM":
                data = points(rows, arm, family)
                if data:
                    ax.plot([r["checkpoint"] for r in data], [r["score"] for r in data],
                            color=STYLE[arm][0], linestyle=":", marker="o", markersize=4,
                            linewidth=1.5, label="20TB no-GRAM（仅两锚点）")
            else:
                line(ax, rows, arm, family, factor=1)
        axis(ax, "相对强 5TB 的分数差")
        ax.set_xlim(45000, 81000)
        ax.set_title(title, loc="left", fontsize=12)
    axes[0].legend(loc="upper left", fontsize=7, ncol=2, frameon=False)
    fig.suptitle("历史 45 项筛选：20TB L 方法对比", x=.06, ha="left", fontsize=17, weight="bold")
    fig.text(.06, .02, "+1.61 出现在 lw2 / 76615 的五族均值，主要受聚类影响；缺失点不插值。45 项与固定 29 项不可换算。", fontsize=9)
    fig.subplots_adjust(left=.06, right=.985, top=.85, bottom=.19, wspace=.25)
    save(fig, "screening45_20tb_methods")


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("protocol", "arm", "checkpoint", "family", "score", "source"))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r["arm"], r["checkpoint"], r["family"])))


def main():
    PLOT_OUT.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.mkdir(parents=True, exist_ok=True)
    setup()
    selected = load_29()
    screening, baseline = load_45()
    coverage = defaultdict(set)
    for row in selected:
        coverage[(row["arm"], row["checkpoint"])].add(row["family"])
    incomplete = {key: families for key, families in coverage.items()
                  if families != {"overall", *FAMILIES}}
    if incomplete:
        raise ValueError(f"Incomplete selected29 checkpoints: {incomplete}")
    write_rows(REPORT_OUT / f"{REPORT_STEM}_selected29_points.csv", selected)
    write_rows(REPORT_OUT / f"{REPORT_STEM}_screening45_deltas.csv", screening)
    winners = scale_29(selected)
    methods_29(selected)
    best45 = scale_45(screening, baseline)
    methods_45(screening)
    manifest = {"selected29": [{"scale": scale, **row} for scale, row in winners],
                "screening45": {"five_tb_reference": baseline, "best_20tb": best45,
                                "one_tb_status": "no complete comparable E50 screening45 point"},
                "sources_sha256": {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in SOURCES.items()},
                "limits": ["selected29 is a posthoc test-selected subset",
                           "selected29 historical v3/v4 and current retests retain separate provenance",
                           "screening45 is E50 single-seed and is not selected29",
                           "one_tb historical 45-item archive is not comparable with screening45 E50"]}
    (REPORT_OUT / f"{REPORT_STEM}_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"plots": str(PLOT_OUT), "report": str(REPORT_OUT),
                      "selected29_winners": [(s, r["arm"], r["checkpoint"], r["score"]) for s, r in winners],
                      "screening45_best": (best45["arm"], best45["checkpoint"], best45["score"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
