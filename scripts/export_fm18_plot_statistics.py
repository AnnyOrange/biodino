#!/usr/bin/env python3
"""Export individual scores and provenance-checked statistics for the FM18/11 figure."""
import csv
import hashlib
import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
MASTER = ROOT / "outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924"
OUT = MASTER / "fm18_idtongji"
STATS = ROOT / "outputs/02_eval_runs/unified_paper/statistics"
ANCHOR = "biodino_20tb_lw5_best"
COLLAB = {
    "e4880ld094_26383": "BioDINO-7B ld094 E4880",
    "E4880_26383": "BioDINO-7B ld098 E4880",
}
FAMILIES = {
    "classification": "分类", "regression": "回归", "retrieval": "检索", "clustering": "聚类",
    "segmentation": "语义分割", "detection_proxy": "检测代理", "box_detection": "框检测",
    "instance_segmentation": "实例分割", "cell_tracking": "跟踪(CTC)",
    "nuclei_detection_segmentation": "细胞核检测/分割", "bone_age_regression": "骨龄回归",
}
PRIMARY = {"balanced_accuracy", "macro_auc", "r2", "mae", "recall_at_1", "nmi", "mDice", "TRA",
           "test_patch_f1", "dsb_mean_precision", "bbox_ap_50_95", "detection_f1_iou50",
           "matched_mask_dice_pooled", "SEG", "DET"}
KEY_FIELDS = ("model", "task", "dataset", "budget", "fold", "metric")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def number(value):
    try:
        return float(value) if math.isfinite(float(value)) else None
    except (TypeError, ValueError):
        return None


def key(model, task, dataset, budget, fold, metric):
    budget = str(budget or "") if task == "segmentation" else ""
    fold = str(fold if fold not in (None, "") else "fixed")
    fold = fold[4:] if task in {"cell_tracking", "nuclei_detection_segmentation"} and fold.startswith("fold") and fold[4:].isdigit() else fold
    if task == "segmentation" and dataset != "pannuke":
        fold = "fixed"
    if task == "cell_tracking" and fold == "0-4":
        fold = "fold0-4 mean"
    if task == "nuclei_detection_segmentation" and fold in ("2-5", "mean_2_5"):
        fold = "fold2-5 mean"
    if task == "instance_segmentation" and fold == "stage1+stage2":
        fold = "stage1+stage2 mean"
    return (model, task, dataset, budget, fold, metric)


def rowkey(row):
    return key(*(row.get(f, "") for f in KEY_FIELDS))


def main_key(model, row):
    family, dataset, metric, fold = (row[f] for f in ("family", "dataset", "metric", "fold_or_stage"))
    lookup = {v: k for k, v in FAMILIES.items()}
    budget = ""
    if family.startswith("语义分割"):
        task, metric = "segmentation", "mDice"
        budget = {"语义分割 E20": "20", "语义分割 E50": "50", "语义分割 均值": "E20/E50 mean"}[family]
        fold = "mean_of_3_rotations" if dataset == "pannuke" else "fixed"
    elif dataset == "nucls_qc":
        task = "nuclei_detection_segmentation"
    elif dataset == "xray_bone":
        task, fold = "bone_age_regression", "fixed"
    else:
        task = lookup[family]
        if task == "classification":
            metric = "macro_auc" if dataset == "chestmnist" else "balanced_accuracy"
        if task == "regression" and metric.startswith("mae"):
            metric = "mae"
        if dataset == "bbbc005":
            fold = "fixed"
    return key(model, task, dataset, budget, fold, metric)


def scale(k):
    return 1 if k[-1] in {"mae", "test_patch_f1"} else 100


def write(name, records):
    path = OUT / name
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    temp.chmod(0o664)
    temp.replace(path)


def add_summary(table, k, value, source, *, sd=None, sd_type="", lo=None, hi=None, note=""):
    value = number(value)
    if value is not None:
        table[k] = dict(value=value, source=source, sd=number(sd), sd_type=sd_type, ci_low=number(lo),
                        ci_high=number(hi), note=note)


def load_points():
    display = {ANCHOR: "BioDINO-L 20TB lw5 79543", **COLLAB}
    mf = json.loads((OUT/"fm18_nature6_dinov3_20261126/main_figure_models.json").read_text())
    display.update({r["model"]: r["display"] for r in mf["main_figure"]})
    top_models = set(display)
    base = rows(OUT/"fm18_id_mean_std_long.csv")
    fm18_models = {r["model"] for r in base}
    table, points, owners, old_cells, main_cells = {}, defaultdict(dict), {}, set(), set()

    def save_point(k, label, value, source):
        value = number(value)
        if value is not None:
            points[k][str(label)] = (value, str(source))

    for r in base:
        k = rowkey(r)
        old_cells.add(k)
        add_summary(table, k, r["value"], r["source"], sd=r["sd"], sd_type=r["sd_source"],
                    lo=r["ci_low"], hi=r["ci_high"], note=r["invalid_reason"])
    for r in rows(OUT/"nature6_20261126/nature6_id_long.csv"):
        k = rowkey(r)
        if k[0] not in top_models:
            continue
        add_summary(table, k, r["value"], r["source"], sd=r["sd"],
                    sd_type="downstream_seed_SD" if r["sd"] else "")

    for r in rows(MASTER/"paper_results.csv"):
        k = rowkey(r)
        if k[0] not in top_models | fm18_models or k[-1] not in PRIMARY or r["metric_status"] != "complete":
            continue
        vals, ids = json.loads(r["seed_values"] or "[]"), json.loads(r["seed_ids"] or "[]")
        source = r["result"] or r["raw_result_path"] or str(MASTER/"paper_results.csv")
        valid_points = vals and len(vals) == len(ids) and number(r["value"]) is not None and abs(mean(vals)-float(r["value"]))<1e-7
        if not valid_points:
            if k not in table and number(r["value"]) is not None:
                add_summary(table, k, r["value"], source, lo=r["ci_low"], hi=r["ci_high"])
            continue
        # Keep pinned benchmark scores if the aggregate cannot be reproduced from this snapshot.
        if k in table and abs(mean(vals)-table[k]["value"])>1e-7:
            continue
        for seed, value in zip(ids, vals):
            save_point(k, seed, value, source)

    for r in rows(OUT/"suxin_verified_plot_points.csv"):
        k = rowkey(r)
        if k[0] not in top_models or k[-1] not in PRIMARY:
            continue
        if r["seed"] == "":
            if k not in table:
                add_summary(table, k, r["value"], r["source"])
        else:
            save_point(k, r["seed"], r["value"], r["source"])
    for name in ("new_fm_nature_20261125/main11_suxin_verified.csv", "main11_external_gaps_20261130/verified_scores.csv"):
        for r in rows(ROOT/"outputs/02_eval_runs"/name):
            if r["model"] not in top_models or r["metric"] not in PRIMARY:
                continue
            tasks = {"ctc":"cell_tracking", "bbbc041":"box_detection", "xray_bone":"bone_age_regression", "nucls_qc":"nuclei_detection_segmentation"}
            if r["dataset"] not in tasks:
                continue
            k = key(r["model"],tasks[r["dataset"]],r["dataset"],"",r["fold"],r["metric"])
            if r["dataset"] == "xray_bone":
                add_summary(table,k,r["value"],r["source"])
            elif r["seed"] != "":
                save_point(k,r["seed"],r["value"],r["source"])

    for file in (MASTER/"7b_collab_unified_20261125/collaborator_results_long.csv",
                 MASTER/"collab_7b_fig3_fig4_e4880_20261126/collab_fig3_new_long.csv"):
        for r in rows(file):
            if r["point"] not in COLLAB or r["metric"] not in PRIMARY:
                continue
            fold = r["fold"]
            if r["task"] == "segmentation" and r["dataset"] == "pannuke" and fold in ("", "three rotations"):
                fold = "mean_of_3_rotations"
            k = key(r["point"],r["task"],r["dataset"],r["budget"],fold,r["metric"])
            source = f"{file}::{r['source']}" + (f":{r['source_line']}" if r.get("source_line") else "")
            if r["seed"].isdigit():
                save_point(k, r["seed"], r["value"], source)
            else:
                add_summary(table, k, r["value"], source)
    # Resolve a few documented five-seed overrides from original retained outputs.
    for model, ds, task, bud in (("dinov2","livecell","segmentation","20"),(ANCHOR,"livecell","detection_proxy","")):
        metric = "mDice" if task == "segmentation" else "test_patch_f1"
        k = key(model,task,ds,bud,"fixed",metric)
        if len(points[k])==5:
            continue
        basepath = ROOT/"outputs/02_eval_runs/unified_paper/results"/model
        pattern = f"segmentation/{ds}/*/E{bud}/seed*/component_result.json" if bud else f"detection_proxy/{ds}/seed*/component_result.json"
        found = {}
        for p in basepath.glob(pattern):
            d=json.loads(p.read_text())
            found[p.parent.name[4:]]=(d["test"]["mDice"] if bud else d[metric],p)
        if set(found)==set("01234") and abs(mean(x[0] for x in found.values())-table[k]["value"])<1e-7:
            for label, (v,p) in found.items():
                save_point(k,label,v,p)

    # One H-optimus-0 fold was reconciled from five valid runs across two archives.
    k = key("hoptimus0","cell_tracking","ctc","","2","TRA")
    archived = ROOT/"outputs/02_eval_runs/unified_paper/results/hoptimus0/ctc/fold2"
    alternate = Path("/mnt/liyixin22/fm/results/hoptimus0/ctc/fold2/seed3/component_result.json")
    candidates = list(archived.glob("seed*/component_result.json")) + [alternate]
    recovered = {}
    for p in candidates:
        if not p.is_file():
            continue
        r = json.loads(p.read_text())
        domains = r["domain_rows"]
        if len(domains)==4 and all(d["status"]=="VALID_COMPLETE" and int(d["ctc_metrics"]["Valid"])==1 for d in domains):
            recovered[str(r["seed"])] = (mean(d["ctc_metrics"]["TRA"] for d in domains),p)
    if set(recovered)==set("01234") and abs(mean(x[0] for x in recovered.values())-table[k]["value"])<1e-7:
        for seed, (value, source) in recovered.items():
            save_point(k,seed,value,source)

    # Every aggregate retains the intersection of seed IDs, with paired budgets/folds averaged within a seed.
    def combine(out, members):
        if not all(points.get(k) for k in members):
            return
        for seed in set.intersection(*(set(points[k]) for k in members)):
            save_point(out, seed, mean(points[k][seed][0] for k in members),
                       " | ".join(dict.fromkeys(points[k][seed][1] for k in members)))

    for model in top_models | fm18_models:
        for bud in ("20","50"):
            ks=[k for k in points if k[:4]==(model,"segmentation","pannuke",bud) and k[4].startswith("pannuke-fold")]
            if len(ks)==3:
                combine(key(model,"segmentation","pannuke",bud,"mean_of_3_rotations","mDice"),ks)
        for ds in sorted({k[2] for k in points if k[1]=="segmentation"}):
            fold="mean_of_3_rotations" if ds=="pannuke" else "fixed"
            combine(key(model,"segmentation",ds,"E20/E50 mean",fold,"mDice"),
                    [key(model,"segmentation",ds,b,fold,"mDice") for b in ("20","50")])
        for task, ds, folds, name, metrics in (
            ("cell_tracking","ctc",tuple(map(str,range(5))),"fold0-4 mean",("TRA","SEG","DET")),
            ("nuclei_detection_segmentation","nucls_qc",tuple(map(str,range(2,6))),"fold2-5 mean",("bbox_ap_50_95","detection_f1_iou50","matched_mask_dice_pooled")),
            ("instance_segmentation","bbbc038-official",("stage1","stage2"),"stage1+stage2 mean",("dsb_mean_precision",)),
        ):
            for metric in metrics:
                combine(key(model,task,ds,"",name,metric),[key(model,task,ds,"",f,metric) for f in folds])
                if ds=="nucls_qc":
                    full = key(model,task,ds,"",name,metric)
                    if "0" in points[full]:
                        save_point(key(model,task,ds,"",name+" (seed0)",metric),"0",*points[full]["0"])
        b = key(model,"box_detection","bbbc041","","fixed","bbox_ap_50_95")
        if "0" in points[b]:
            save_point(key(model,b[1],b[2],"","fixed (seed0)",b[-1]),"0",*points[b]["0"])

    main = rows(OUT/"main11_biodino7b_ld094_ld098_per_dataset.csv")
    for r in main:
        for m in top_models:
            k=main_key(m,r)
            main_cells.add(k)
            if k not in table and not points.get(k):
                v=number(r.get(display[m]))
                if v is not None:
                    if m in COLLAB and k[1] not in {"classification","regression","retrieval","bone_age_regression"}:
                        save_point(k,"0",v/scale(k),str(OUT/"main11_biodino7b_ld094_ld098_per_dataset.csv"))
                    else:
                        add_summary(table,k,v/scale(k),str(OUT/"main11_biodino7b_ld094_ld098_per_dataset.csv"),note="reported figure value")

    for k in points:
        if k[0] in top_models and k[2]=="nucls_qc" and k[4] in {"2","3","4","5","fold2-5 mean"}:
            main_cells.add(k)
    for k, values in points.items():
        if not values:
            continue
        scores=[v for v,_ in values.values()]
        current=table.get(k)
        if current and current["sd_type"].startswith("downstream") and current["sd"] is not None and len(scores)<2:
            continue
        source=current["source"] if current else next(iter(values.values()))[1]
        note=""
        if current and abs(mean(scores)-current["value"])>1e-7:
            source=next(iter(values.values()))[1]
            note="actual seed points refreshed prior aggregate"
        add_summary(table,k,mean(scores),source,sd=stdev(scores) if len(scores)>1 else None,
                    sd_type="downstream_seed_SD" if len(scores)>1 else "",note=note)
        owners[k]=len(scores)

    corrected = OUT/"bbbc005_corrected_paired_statistics.json"
    corrected_data = json.loads(corrected.read_text()) if corrected.exists() else {"points":[],"paired":[]}
    scores = { (r["model"],m): r for r in rows(OUT/"bbbc005_corrected_scores.csv") for m in ("r2","mae") }
    for k in list(table):
        if k[1:3] != ("regression","bbbc005") or k[4]!="fixed":
            continue
        legacy=key(k[0],k[1],k[2],"","legacy labels",k[-1])
        table[legacy]=table.pop(k)
        if k in old_cells:
            old_cells.remove(k)
            old_cells.add(legacy)
    for (model,metric), r in scores.items():
        if model not in top_models:
            continue
        k=key(model,"regression","bbbc005","","fixed",metric)
        stats=next((x for x in corrected_data["points"] if x["model"]==model and x["metric"]==metric),{})
        add_summary(table,k,r[metric],r["source"],sd=stats.get("sd"),
                    sd_type="test_bootstrap_SD" if stats else "",lo=stats.get("ci_low"),hi=stats.get("ci_high"),
                    note="corrected count labels; split "+r["split_sha256"])
    additional = {"points":[], "paired":[]}
    for name in ("newfm_grouped_statistics.json","newfm_retrieval_statistics.json","l_missing_mae_statistics.json"):
        additional_path=OUT/name
        if additional_path.exists():
            package=json.loads(additional_path.read_text())
            for kind in additional:
                additional[kind].extend(dict(r, evidence_file=name) for r in package.get(kind,[]))
    for r in additional["points"]:
        k=key(r["model"],r["task"],r["dataset"],"","fixed",r["metric"])
        if not owners.get(k) and (k not in table or abs(table[k]["value"]-r["value"])<1e-7):
            add_summary(table,k,r["value"],r["source"],sd=r["sd"],sd_type="test_bootstrap_SD",
                        lo=r["ci_low"],hi=r["ci_high"],note="2,000 grouped test bootstrap draws")
    return display, fm18_models, table, points, owners, old_cells, main_cells, corrected_data, additional


def export_scores(display, fm18_models, table, points, owners, old_cells, main_cells):
    summaries, individual = [], []
    for k in sorted(table.keys()|main_cells):
        r=table.get(k, {})
        model, task, _, _, _, metric=k
        if model not in display and k not in old_cells:
            continue
        scope = "|".join(label for condition,label in ((k in main_cells,"main11_plus_BioDINO"),(k in old_cells,"FM18_L")) if condition)
        meta=dict(zip(KEY_FIELDS,k),display_name=display.get(model,model),family=FAMILIES.get(task,task),figure_scope=scope)
        seed_points=points.get(k,{}) if owners.get(k) else {}
        n=owners.get(k,0)
        center=r.get("value")
        sd=r.get("sd")
        is_bbbc005=k[2]=="bbbc005"
        label_version=("legacy_count_labels" if k[4]=="legacy labels" else
                       "corrected_count_labels" if center is not None else "corrected_labels_unavailable") if is_bbbc005 else ""
        main_panel_eligible=(label_version=="corrected_count_labels") if is_bbbc005 else center is not None
        if is_bbbc005 and center is None and (k[:4]+("legacy labels",k[-1])) in table:
            label_version="legacy_only_corrected_unavailable"
        meta.update(label_version=label_version,main_panel_eligible=main_panel_eligible)
        summaries.append(dict(**meta,mean=center,std=sd,std_type=r.get("sd_type",""),n_seeds=n,
                              seed_ids=json.dumps(sorted(seed_points)),expected_seed_count=5 if n else "",
                              ci_low=r.get("ci_low"),ci_high=r.get("ci_high"),plot_multiplier=scale(k),
                              plot_mean=center*scale(k) if center is not None else None,
                              plot_std=sd*scale(k) if sd is not None else None,
                              status=("missing" if center is None else "five_seeds" if n==5 else f"{n}_seed_points" if n else
                                      "point_and_test_bootstrap" if sd is not None and r.get("sd_type")=="test_bootstrap_SD" else
                                      "aggregate_seed_points_unavailable" if sd is not None else "point_only"),
                              note=r.get("note",""), source=r.get("source","")))
        if seed_points:
            for seed, (value,source) in sorted(seed_points.items()):
                individual.append(dict(**meta,point_kind="downstream_seed",seed=seed,value=value,plot_value=value*scale(k),source=source))
        elif center is not None:
            individual.append(dict(**meta,point_kind="dataset_point",seed="",value=center,plot_value=center*scale(k),source=r["source"]))
    write("figure_mean_std.csv",summaries)
    write("figure_points.csv",individual)
    return summaries


@lru_cache(maxsize=None)
def source_digest(path):
    p=Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() and p.stat().st_size<2**20 else None


@lru_cache(maxsize=None)
def prediction_digest(component):
    path=Path(component)
    if not path.is_file() or path.stat().st_size>=2**20 or path.suffix!=".json":
        return None
    result=json.loads(path.read_text())
    prediction=Path(result.get("prediction_path") or "")
    if not prediction.is_file():
        return None
    digest=hashlib.sha256()
    with prediction.open("rb") as handle:
        for part in iter(lambda: handle.read(1024*1024),b""):
            digest.update(part)
    return digest.hexdigest()


def export_pairs(display, fm18_models, table, main_cells, corrected, additional):
    targets = (fm18_models|set(display))-{ANCHOR}
    valid, rejected = [], []
    stored = {}
    # Preserve the original correction alongside the fixed FM18 and Main11 families.
    for r in rows(MASTER/"model_comparisons.csv"):
        if r["candidate"]==ANCHOR and r["reference"] in targets and number(r["p_two_sided"]) is not None:
            stored[(r["source"],r["metric"])]=r
    for root in (STATS,*(STATS/x for x in ("retrieval","clustering","native_box","nucls"))):
        for path in root.glob(f"{ANCHOR}__vs__*.json"):
            r=json.loads(path.read_text())
            model, task, ds = r.get("reference"),r.get("task"),r.get("dataset")
            if model not in targets or task not in FAMILIES:
                continue
            budget, fold = r.get("budget"),r.get("fold")
            if ds=="bbbc005":
                fold="legacy labels"
            for metric, rec in r.get("metrics",{}).items():
                if metric not in PRIMARY or number(rec.get("p_two_sided")) is None:
                    continue
                a=key(ANCHOR,task,ds,budget,fold,metric)
                b=key(model,task,ds,budget,fold,metric)
                if a not in table or b not in table:
                    continue
                expected=table[a]["value"]-table[b]["value"]
                actual=number(rec.get("difference"))
                expected_hashes=r.get("provenance",{}).get("component_sha256",[])
                hashes_match=True
                if isinstance(expected_hashes,list) and len(expected_hashes)==2:
                    prediction_hashes=r["provenance"].get("prediction_sha256",[])
                    for i,(k,h) in enumerate(zip((a,b),expected_hashes)):
                        current=source_digest(table[k]["source"])
                        if current is not None and current!=h:
                            matches_prediction=(len(prediction_hashes)==2 and
                                                prediction_digest(table[k]["source"])==prediction_hashes[i])
                            hashes_match=hashes_match and matches_prediction
                if not hashes_match or actual is None or abs(actual-expected)>1e-7:
                    rejected.append({"candidate":ANCHOR,"reference":model,"task":task,"dataset":ds,
                                     "fold":a[4],"budget":a[3],"metric":metric,"saved_delta":actual,
                                     "current_delta":expected,"source":str(path),"reason":
                                     "archived difference differs from figure points" if hashes_match else "component fingerprint changed"})
                    continue
                archived=stored.get((str(path),metric),{})
                grouped=r.get("primary_grouping_verified",r.get("primary_independent_groups_verified",archived.get("primary_grouping_verified","")))
                valid.append(dict(candidate=ANCHOR,reference=model,task=task,dataset=ds,budget=a[3],fold=a[4],metric=metric,
                                  difference=actual,ci_low=rec.get("ci_low"),ci_high=rec.get("ci_high"),
                                  p_two_sided=number(rec["p_two_sided"]),p_holm_fm18="",p_holm_main11="",
                                  p_holm_original=archived.get("p_holm",""),n_groups=r.get("n_groups"),
                                  primary_grouping_verified=grouped,method=r.get("test_definition",""),
                                  scope_note="exploratory; the L checkpoint was retrospectively selected",source=str(path)))
    new_pairs = [(dict(r,task="regression",dataset="bbbc005"),"bbbc005_corrected_paired_statistics.json",
                  "corrected count labels; retrospective L checkpoint") for r in corrected["paired"]]
    new_pairs += [(r,r["evidence_file"],"identical locked test groups; retrospective L checkpoint")
                  for r in additional["paired"]]
    for rec, source, note in new_pairs:
        model,task,ds,metric=(rec[k] for k in ("model","task","dataset","metric"))
        if model not in targets:
            continue
        a=key(ANCHOR,task,ds,"","fixed",metric); b=key(model,task,ds,"","fixed",metric)
        if a not in table or b not in table or abs(table[a]["value"]-table[b]["value"]-rec["difference"])>1e-7:
            continue
        valid.append(dict(candidate=ANCHOR,reference=model,task=task,dataset=ds,budget="",fold="fixed",
                          metric=metric,difference=rec["difference"],ci_low=rec["ci_low"],ci_high=rec["ci_high"],
                          p_two_sided=rec["p_two_sided"],p_holm_fm18="",p_holm_main11="",p_holm_original="",
                          n_groups=rec["n_groups"],primary_grouping_verified=rec.get("primary_grouping_verified",""),
                          method="Two-sided paired swaps of whole recorded test groups; 10000 draws",
                          scope_note=note, source=str(OUT/source)))
    def id_of(r):
        return (r["reference"],r["task"],r["dataset"],r["budget"],r["fold"],r["metric"])
    valid = list({id_of(r): r for r in valid}.values())
    for name, models in (("p_holm_fm18",fm18_models-{ANCHOR}),("p_holm_main11",set(display)-set(COLLAB)-{ANCHOR})):
        families=defaultdict(list)
        for r in valid:
            if r["reference"] in models:
                rkey=tuple(r[k] for k in ("reference","task","dataset","budget","fold","metric"))
                if name=="p_holm_main11" and rkey not in main_cells:
                    continue
                families[id_of(r)[1:]].append(r)
        for rs in families.values():
            prev=0
            for i,r in enumerate(sorted(rs,key=lambda r:r["p_two_sided"])):
                prev=max(prev,min(1.,r["p_two_sided"]*(len(models)-i)))
                r[name]=prev
    valid.sort(key=id_of)
    for r in valid:
        r["label_version"] = ("legacy_count_labels" if r["fold"]=="legacy labels" else "corrected_count_labels") if r["dataset"]=="bbbc005" else ""
    write("figure_pvalues.csv",valid)
    if rejected:
        write("figure_pvalues_rejected.csv",rejected)
    return valid, rejected


def export_main_plot(summaries, points, paired):
    pair_index={(r["reference"],r["task"],r["dataset"],r["budget"],r["fold"],r["metric"]):r for r in paired}
    main = []
    display = {r["model"] for r in summaries if "main11_plus_BioDINO" in r["figure_scope"]}
    for r in summaries:
        history = r["dataset"]=="bbbc005" and r["fold"]=="legacy labels" and r["model"] in display
        if "main11_plus_BioDINO" not in r["figure_scope"] and not history:
            continue
        k=tuple(r[f] for f in KEY_FIELDS)
        seed_values = points.get(k,{}) if r["n_seeds"] else {}
        rec=pair_index.get(k,{})
        p=rec.get("p_two_sided")
        p_status=("available" if p is not None else "anchor" if k[0]==ANCHOR else
                  "no_aligned_sample_predictions_from_collaborator" if k[0] in COLLAB else
                  "no_current_matched_paired_test")
        main.append(dict(**r, **{f"seed{i}":seed_values[str(i)][0] if str(i) in seed_values else "" for i in range(5)},
                         p_reference_model=ANCHOR, p_two_sided_vs_l=p, p_holm_main11_vs_l=rec.get("p_holm_main11"),
                         difference_l_minus_model=rec.get("difference"), p_value_status=p_status,
                         p_source=rec.get("source","")))
    write("figure_main_plot_ready.csv",main)


def export_bbbc005(summaries):
    by_model=defaultdict(dict)
    for r in summaries:
        if r["dataset"]=="bbbc005" and r["mean"] is not None:
            by_model[r["model"]][r["label_version"],r["metric"]]=r
    result=[]
    for model, versions in sorted(by_model.items()):
        corrected=any(v=="corrected_count_labels" for v,_ in versions)
        legacy=any(v=="legacy_count_labels" for v,_ in versions)
        cell=lambda version,metric: versions.get((version,metric),{})
        old=cell("legacy_count_labels","mae") or cell("legacy_count_labels","r2")
        new=cell("corrected_count_labels","mae") or cell("corrected_count_labels","r2")
        result.append(dict(model=model,display_name=(new or old)["display_name"],
                           label_status="both_versions" if corrected and legacy else
                                        "corrected_only" if corrected else "legacy_only",
                           legacy_r2=cell("legacy_count_labels","r2").get("mean"),
                           legacy_r2_std=cell("legacy_count_labels","r2").get("std"),
                           legacy_mae=cell("legacy_count_labels","mae").get("mean"),
                           legacy_mae_std=cell("legacy_count_labels","mae").get("std"),
                           corrected_r2=cell("corrected_count_labels","r2").get("mean"),
                           corrected_r2_std=cell("corrected_count_labels","r2").get("std"),
                           corrected_mae=cell("corrected_count_labels","mae").get("mean"),
                           corrected_mae_std=cell("corrected_count_labels","mae").get("std"),
                           legacy_source=old.get("source"),corrected_source=new.get("source")))
    write("bbbc005_label_audit.csv",result)


if __name__ == "__main__":
    display, fm18, table, points, owners, old, main, corrected, additional = load_points()
    summaries=export_scores(display,fm18,table,points,owners,old,main)
    paired,rejected=export_pairs(display,fm18,table,main,corrected,additional)
    export_main_plot(summaries,points,paired)
    export_bbbc005(summaries)
    print("summary rows",len(summaries),"five seeds",sum(r["n_seeds"]==5 for r in summaries),
          "test bootstrap",sum(r["std_type"]=="test_bootstrap_SD" for r in summaries),
          "p values",len(paired),"unmatched archived p values",len(rejected))
