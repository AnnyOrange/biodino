#!/usr/bin/env python3
"""Draw BloodMNIST K10 compute, model, and data scaling panels at 18-40%."""
from __future__ import annotations

import csv
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
import numpy as np

from plot_bloodmnist_k10_cscale_axes import (
    C0,
    COLORS,
    INK,
    MODELS,
    OUT,
    PARAMS,
    POOLS,
    POOL_AREA,
    POOL_SAMPLES,
    ROOT,
    compute_flops,
    load_dscale_points,
    load_k10_points,
    pow10_tick,
    style_axes,
    superscript,
)
from ppt_friendly_svg import configure_matplotlib, sanitize_svg_file


Y_TICKS = (18, 20, 24, 28, 32, 36, 40)
E15_DATA = ROOT / "plot/fig2/kshot/kshot_merged.csv"
COMBINED_CM = (12.4, 4.3)  # width, height


def load_e15_points() -> list[dict]:
    seeds: dict[tuple[str, int], dict[str, float]] = defaultdict(dict)
    with E15_DATA.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if (row.get("axis"), row.get("pool"), row.get("dataset"), row.get("k")) != (
                "compute", "1M", "bloodmnist", "10"
            ) or row.get("model") not in MODELS or row.get("epoch") != "15":
                continue
            seeds[(row["model"], int(row["ckpt"]))][row["seed"]] = 100 * float(row["error_balanced"])
    points = []
    for (model, ckpt), values in seeds.items():
        if set(values) != {"0", "1", "2"}:
            raise ValueError(f"Incomplete e15 seeds: {model} ck{ckpt}")
        points.append({"model": model, "pool": "1M", "ckpt": ckpt, "tag": "e15",
                       "compute": compute_flops(model, ckpt), "error": float(np.mean(list(values.values())))})
    if len(points) != len(MODELS):
        raise ValueError(f"Expected four e15 endpoints, got {len(points)}")
    return points


def load_compute_endpoints(cscale_points: list[dict], dscale_points: list[dict]) -> list[dict]:
    points = [dict(point, pool="1M", tag=point["endpoint"])
              for point in cscale_points if point["endpoint"] in {"e1", "e2", "e4"}]
    points.extend(dict(point, tag="d-e8", compute=compute_flops(point["model"], point["ckpt"]))
                  for point in dscale_points if point["epoch"] == 8)
    points.extend(load_e15_points())
    if len(points) != 32:
        raise ValueError(f"Expected 32 eligible compute endpoints, got {len(points)}")
    return points


def pareto_front(points: list[dict]) -> list[dict]:
    front = []
    best = np.inf
    for point in sorted(points, key=lambda p: p["compute"]):
        if point["error"] < best - 1e-12:
            front.append(point)
            best = point["error"]
    return front


def fit_saturating(points: list[dict]) -> tuple[float, float, float, float]:
    """Fit the Fig.2 specification's saturating law to eligible Pareto endpoints."""
    front = pareto_front(points)
    if len(front) < 4:
        raise ValueError("At least four Pareto endpoints are needed for the compute fit")
    x = np.array([p["compute"] / C0 for p in front])
    y = np.array([p["error"] for p in front])
    candidates = []
    for floor in np.linspace(0, 0.99 * min(y), 25):
        for shift in np.r_[0, np.logspace(-3, 1, 20)]:
            slope, intercept = np.polyfit(np.log(x + shift), np.log(y - floor), 1)
            amplitude, exponent = float(np.exp(intercept)), float(-slope)
            if amplitude <= 0 or exponent <= 0:
                continue
            prediction = floor + amplitude * (x + shift) ** -exponent
            mse = float(np.mean((prediction - y) ** 2))
            candidates.append((mse, exponent, amplitude, float(floor), float(shift)))
    if not candidates:
        raise ValueError("No valid saturating fit for compute endpoints")
    _, exponent, amplitude, floor, shift = min(candidates)
    return amplitude, exponent, floor, shift


def fit_label(fit: tuple[float, float, float, float]) -> str:
    amplitude, exponent, floor, shift = fit
    if floor < 0.005 and shift < 0.005:
        return f"E={amplitude:.2f}(C/10{superscript('18')}){superscript(f'-{exponent:.2f}')}"
    return (f"E={floor:.2f}+{amplitude:.2f}(C/10{superscript('18')}+{shift:.2f})"
            f"{superscript(f'-{exponent:.2f}')}")


def marker_legends(fig) -> None:
    model_handles = [Line2D([], [], color=COLORS[m], marker="o", linestyle="none",
                            markersize=6, label=m) for m in MODELS]
    pool_handles = [Line2D([], [], color="#757F88", marker="o", linestyle="none",
                           markersize=np.sqrt(POOL_AREA[p]) * 0.9, label=p) for p in POOLS]
    fig.legend(handles=model_handles, loc="upper center", bbox_to_anchor=(0.3, 0.99),
               ncol=4, frameon=False, fontsize=8)
    fig.legend(handles=pool_handles, loc="upper center", bbox_to_anchor=(0.75, 0.99),
               ncol=4, frameon=False, fontsize=8, title="Unique images", title_fontsize=8)


def fixed_y(ax) -> None:
    ax.set_yscale("log")
    ax.set_ylim(18, 40)
    ax.yaxis.set_major_locator(mticker.FixedLocator(Y_TICKS))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
    ax.yaxis.set_minor_locator(mticker.NullLocator())


def draw_c(ax, points: list[dict], compact: bool = False) -> None:
    style_axes(ax)
    chain_tags = ("e1", "e2", "e4", "e15")
    for model in MODELS:
        sequence = {p["tag"]: p for p in points if p["model"] == model and p["pool"] == "1M"}
        for left, right in zip(chain_tags, chain_tags[1:]):
            if left in sequence and right in sequence:
                ax.plot([sequence[left]["compute"], sequence[right]["compute"]],
                        [sequence[left]["error"], sequence[right]["error"]],
                        color=COLORS[model], linewidth=0.9, alpha=0.28, zorder=1)
    for point in points:
        ax.scatter(point["compute"], point["error"], s=POOL_AREA[point["pool"]],
                   color=COLORS[point["model"]], edgecolor="white", linewidth=0.55, zorder=3)

    fit = fit_saturating(points)
    x = np.array([p["compute"] for p in points])
    grid = np.geomspace(x.min() * 0.85, x.max() * 1.15, 200)
    amplitude, exponent, floor, shift = fit
    ax.plot(grid, floor + amplitude * (grid / C0 + shift) ** -exponent,
            color=INK, linestyle="--", linewidth=1.5, zorder=2)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(pow10_tick))
    ax.set_xlabel("Pretrain FLOPs" if not compact else "FLOPs")
    ax.set_ylabel("10-shot balanced error (%)")
    ax.set_title("C  Compute", loc="left")
    fixed_y(ax)
    if not compact:
        ax.text(0.03, 0.04, fit_label(fit), transform=ax.transAxes, fontsize=8, color=INK)
        ax.text(0.03, 0.10, f"Pareto fit: {len(pareto_front(points))}/{len(points)} endpoints",
                transform=ax.transAxes, fontsize=7, color=INK)


def draw_n(ax, c_points: list[dict], d_points: list[dict], compact: bool = False) -> None:
    style_axes(ax)
    for point in d_points:
        ax.scatter(PARAMS[point["model"]], point["error"], s=POOL_AREA[point["pool"]] * 0.7,
                   color="#C8CED4", alpha=0.48, linewidth=0, zorder=1)
    for point in c_points:
        ax.scatter(PARAMS[point["model"]], point["error"], s=POOL_AREA[point["pool"]],
                   color="#C8CED4", alpha=0.48, linewidth=0, zorder=1)

    best = [min((p for p in [*c_points, *d_points] if p["model"] == model),
                key=lambda p: p["error"]) for model in MODELS]
    ax.plot([PARAMS[p["model"]] for p in best], [p["error"] for p in best],
            color=INK, linestyle="--", linewidth=1.2, zorder=2)
    for point in best:
        ax.scatter(PARAMS[point["model"]], point["error"], s=90,
                   color=COLORS[point["model"]], edgecolor="white", linewidth=0.6, zorder=3)
    ax.set_xscale("log")
    ax.set_xticks([PARAMS[m] for m in MODELS], MODELS)
    ax.set_xlabel("Model size" if not compact else "Parameters")
    if not compact:
        ax.set_ylabel("10-shot balanced error (%)")
    ax.set_title("N  Model", loc="left")
    fixed_y(ax)
    if not compact:
        ax.text(0.02, 0.04, f"Best per model; {len(c_points) + len(d_points)} observations shown",
                transform=ax.transAxes, fontsize=7.5, color=INK)


def draw_d(ax, points: list[dict], compact: bool = False) -> None:
    style_axes(ax)
    for point in points:
        ax.scatter(point["samples"], point["error"], s=POOL_AREA[point["pool"]] * 0.6,
                   color="#C8CED4", alpha=0.40, linewidth=0, zorder=1)

    best = [min((p for p in points if p["pool"] == pool), key=lambda p: p["error"])
            for pool in POOLS]
    ax.plot([p["samples"] for p in best], [p["error"] for p in best],
            color=INK, linestyle="--", linewidth=1.3, zorder=2)
    for point in best:
        ax.scatter(point["samples"], point["error"], s=POOL_AREA[point["pool"]],
                   color=COLORS[point["model"]], edgecolor="white", linewidth=0.6, zorder=3)
        if not compact:
            ax.annotate(f'{point["error"]:.2f}', (point["samples"], point["error"]),
                        xytext=(0, -13), textcoords="offset points", ha="center",
                        fontsize=8, color=INK)

    ax.set_xscale("log")
    ax.set_xticks([POOL_SAMPLES[p] for p in POOLS], POOLS)
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xlabel("Unique pretrain images" if not compact else "Unique images")
    if not compact:
        ax.set_ylabel("10-shot balanced error (%)")
    ax.set_title("D  Data: best per pool" if not compact else "D  Data", loc="left")
    fixed_y(ax)
    if not compact:
        ax.text(0.02, 0.96, "Best of all models and checkpoints at each pool",
                transform=ax.transAxes, va="top", fontsize=7.5, color=INK)


def save(fig, stem: str, exact_size: bool = False) -> None:
    for suffix in ("png", "svg"):
        path = OUT / f"{stem}.{suffix}"
        fig.savefig(path, dpi=300 if suffix == "png" else None,
                    bbox_inches=None if exact_size else "tight")
        if suffix == "svg":
            sanitize_svg_file(path)
        print(path)


def export_points(cscale_points: list[dict], d_points: list[dict],
                  c_points: list[dict], n_extra: list[dict]) -> None:
    """Write the observation means used by the three panels and their selections."""
    frontier = {(p["model"], p["pool"], p["tag"], p["ckpt"])
                for p in pareto_front(c_points)}
    n_best = {p["model"]: min((q for q in [*n_extra, *d_points]
                              if q["model"] == p["model"]), key=lambda q: q["error"])
              for p in cscale_points}
    d_best = {pool: min((p for p in d_points if p["pool"] == pool),
                        key=lambda p: p["error"]) for pool in POOLS}
    rows = []
    for group, points in (("C-scale", cscale_points), ("D-scale", d_points),
                          ("C-scale-e15", [p for p in c_points if p["tag"] == "e15"])):
        for p in points:
            model, pool, ckpt = p["model"], p.get("pool", "1M"), p["ckpt"]
            epoch = p.get("endpoint", p.get("epoch", p.get("tag")))
            tag = f"d-e8" if group == "D-scale" and epoch == 8 else str(epoch)
            is_c = group == "C-scale-e15" or (group == "C-scale" and epoch in {"e1", "e2", "e4"}) or (group == "D-scale" and epoch == 8)
            source = ("plot/fig2/data/bloodmnist_cscale_k10_prop15_20260915.csv"
                      if group == "C-scale" else
                      "plot/fig2/kshot/kshot_merged.csv" if group == "C-scale-e15" else
                      "outputs/auto_eval_logs/hs6_kshot_feat_20260901/kshot.csv; plot/fig2/kshot/kshot_merged.csv; plot/fig2/data/bloodmnist_hplus_dscale_k10_allckpt_20260908.csv")
            rows.append({
                "source_group": group, "source_files": source, "model": model,
                "pool": pool, "unique_images": POOL_SAMPLES[pool],
                "epoch": epoch, "ckpt": ckpt, "flops": f"{compute_flops(model, ckpt):.0f}",
                "flops_1e18": f"{compute_flops(model, ckpt) / C0:.9f}",
                "parameters": f"{PARAMS[model]:.0f}", "balanced_error_pct": f"{p['error']:.9f}",
                "C": int(is_c), "N": 1, "D": int(group == "D-scale"),
                "C_pareto": int(is_c and (model, pool, tag, ckpt) in frontier),
                "N_best": int(ckpt == n_best[model]["ckpt"]
                              and abs(p["error"] - n_best[model]["error"]) < 1e-10),
                "D_best": int(group == "D-scale" and p is d_best[pool]),
            })
    path = OUT / "bloodmnist_k10_cnd_18_40_logy_points.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(path)


def main() -> None:
    configure_matplotlib()
    plt.rcParams.update({"figure.facecolor": "white", "savefig.facecolor": "white"})
    cscale_points = load_k10_points()
    d_points = load_dscale_points()
    c_points = load_compute_endpoints(cscale_points, d_points)
    n_extra = [*(dict(p, pool="1M") for p in cscale_points),
               *(p for p in c_points if p["tag"] == "e15")]
    front = pareto_front(c_points)
    print(f"C endpoints={len(c_points)} Pareto={len(front)} fit={fit_label(fit_saturating(c_points))}")
    OUT.mkdir(parents=True, exist_ok=True)
    export_points(cscale_points, d_points, c_points, n_extra)
    panels = (
        ("c", lambda ax: draw_c(ax, c_points)),
        ("n", lambda ax: draw_n(ax, n_extra, d_points)),
        ("d", lambda ax: draw_d(ax, d_points)),
    )
    for key, draw in panels:
        fig, ax = plt.subplots(figsize=(6.2, 4.6))
        draw(ax)
        if key == "c":
            marker_legends(fig)
            fig.tight_layout(rect=(0, 0, 1, 0.92))
        else:
            fig.tight_layout()
        save(fig, f"bloodmnist_k10_{key}_18_40_logy")
        plt.close(fig)

    fig = plt.figure(figsize=(COMBINED_CM[0] / 2.54, COMBINED_CM[1] / 2.54))
    axes = [fig.add_axes(box) for box in ((0.115, 0.22, 0.235, 0.46),
                                           (0.445, 0.22, 0.215, 0.46),
                                           (0.745, 0.22, 0.225, 0.46))]
    draw_c(axes[0], c_points, compact=True)
    draw_n(axes[1], n_extra, d_points, compact=True)
    draw_d(axes[2], d_points, compact=True)
    model_handles = [Line2D([], [], color=COLORS[m], marker="o", linestyle="none",
                            markersize=4, label=m) for m in MODELS]
    pool_handles = [Line2D([], [], color="#757F88", marker="o", linestyle="none",
                           markersize=np.sqrt(POOL_AREA[p]) * 0.55, label=p) for p in POOLS]
    fig.legend(handles=model_handles, loc="upper left", bbox_to_anchor=(0.105, 1.005),
               ncol=4, columnspacing=0.75, handletextpad=0.25, frameon=False, fontsize=7)
    fig.legend(handles=pool_handles, loc="upper right", bbox_to_anchor=(0.99, 1.005),
               ncol=4, columnspacing=0.7, handletextpad=0.25, frameon=False, fontsize=7)
    fig.text(0.12, 0.79, fit_label(fit_saturating(c_points)), fontsize=7, color=INK)
    for ax in axes:
        for collection in ax.collections:
            collection.set_sizes(collection.get_sizes() * 0.22)
        for item in [ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label,
                     *ax.get_xticklabels(), *ax.get_yticklabels(), *ax.texts]:
            item.set_fontsize(7)
        ax.tick_params(axis="both", which="major", length=2, width=0.5, pad=1)
        for spine in ax.spines.values():
            spine.set_linewidth(0.5)
    save(fig, "bloodmnist_k10_cnd_18_40_logy", exact_size=True)
    plt.close(fig)


if __name__ == "__main__":
    main()
