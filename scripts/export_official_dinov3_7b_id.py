#!/usr/bin/env python3
"""Collect the official fp8-off checkpoint's FM-ID receipts and publish compact tables."""
import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev

MODEL = "dinov3_official_7b_fp8off_ck0"
REPORT = Path(__file__).resolve().parents[1] / (
    "outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924/official_dinov3_7b_id_20261201")
REMOTE = Path("/data_2/suxin/runs/hplus_fmid_20261109")
EVAL = REMOTE / "hd/dinov3/outputs/02_eval_runs"
UP = EVAL / "unified_paper"
CORE = UP / "results" / MODEL
CTC = REMOTE / "ctcroot/outputs/02_eval_runs/unified_paper/results" / MODEL
AUTHOR = UP / "author_task_v2/results" / MODEL
SEEDS = set(range(5))


def obj(path):
    return json.loads(path.read_text())


def collect():
    entries, counts = [], Counter()

    def add(path, scope, task, dataset, metrics, *, seed=None, fold="fixed", budget="", protocol="",
            label_version=""):
        for name, raw in metrics.items():
            value = float(raw)
            if not math.isfinite(value):
                raise ValueError(f"Non-finite metric {name}: {path}")
            unit = "percent" if name == "test_patch_f1" else "months" if name == "mae_months" else (
                "native_target_units" if name == "mae" else "fraction")
            entries.append(dict(model=MODEL,scope=scope,task=task,dataset=dataset,budget=budget,fold=str(fold),
                                metric=name,seed=seed,value=value,unit=unit,label_version=label_version,
                                protocol=protocol,source=str(path),
                                result_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))

    def verify(r, path, seeded=False, field="seed"):
        if r.get("model") != MODEL:
            raise ValueError(f"Unexpected checkpoint identity in {path}")
        if not seeded:
            return None
        from_dir = int(re.fullmatch(r"seed([0-4])", path.parent.name)[1])
        if int(r[field]) != from_dir:
            raise ValueError(f"Seed/path mismatch in {path}")
        return from_dir

    for path in sorted(CORE.glob("global/*/component_result.json")):
        r = obj(path)
        verify(r,path)
        if r["task"] == "classification":
            key = "macro_auc" if r["dataset"] == "chestmnist" else "balanced_accuracy"
            selected = {key:r[key]}
        else:
            selected = {k:r[k] for k in ("r2","mae")}
        if r["training_seed"] != "not_applicable" or r["required_seeds"] != 0:
            raise ValueError(f"Unexpected randomized global head in {path}")
        add(path,"FM-ID",r["task"],r["dataset"],selected,protocol=r["protocol"],
            label_version="legacy_count_labels" if r["dataset"] == "bbbc005" else "")
        counts[r["task"]] += 1
    corrected = (REMOTE.parent / "fm_uni_layerscale_rerun_20261106/hd/dinov3/outputs/02_eval_runs"
                 / "main11_bbbc005_corrected/results" / MODEL / "global/bbbc005/component_result.json")
    if corrected.is_file():
        r = obj(corrected)
        verify(r,corrected)
        if r["split_sha256"] != "393b3cad45489020224e5c8567c7d6f0cc0c54e82d449f8ac7ae34e8b3a3cfb1":
            raise ValueError("Wrong corrected BBBC005 manifest")
        add(corrected,"BBBC005 corrected","regression","bbbc005",{k:r[k] for k in ("r2","mae")},
            protocol=r["protocol"],label_version="corrected_count_labels")
        counts["bbbc005_corrected"] += 1

    for path in sorted(CORE.glob("retrieval_clustering/*/retrieval_result.json")):
        r = obj(path)
        verify(r,path)
        add(path,"FM-ID","retrieval",r["dataset"],{"recall_at_1":r["metrics"]["recall_at_1"]},
            protocol=r["protocol"])
        counts["retrieval"] += 1

    for path in sorted(CORE.glob("retrieval_clustering/*/seed*/clustering_result.json")):
        r = obj(path)
        seed = verify(r,path,True)
        add(path,"FM-ID","clustering",r["dataset"],{"nmi":r["metrics"]["nmi"]},seed=seed,
            protocol=r["protocol"])
        counts["clustering"] += 1

    for path in sorted(CORE.glob("segmentation/*/*/E*/seed*/component_result.json")):
        r = obj(path)
        seed = verify(r,path,True)
        dataset,split,budget = path.parts[-5:-2]
        if (r["dataset"],r["split"],int(r["budget"])) != (dataset,split,int(budget[1:])):
            raise ValueError(f"Segmentation result identity mismatch: {path}")
        fold = split if dataset=="pannuke" else "fixed"
        add(path,"FM-ID","segmentation",dataset,{"mDice":r["test"]["mDice"]},seed=seed,
            fold=fold,budget=budget,protocol=split)
        counts["segmentation"] += 1

    for path in sorted(CORE.glob("detection_proxy/*/seed*/component_result.json")):
        r = obj(path)
        seed = verify(r,path,True)
        add(path,"FM-ID","detection_proxy",r["dataset"],{"test_patch_f1":r["test_patch_f1"]},
            seed=seed,protocol=r["protocol"])
        counts["detection_proxy"] += 1

    for scope, base, dataset in (("FM-ID",CORE,"bccd"),("Fig3 supplement",AUTHOR,"bbbc041"),
                                 ("OOD supplement",AUTHOR,"rsna_pneumonia")):
        for path in sorted(base.glob(f"native_box/{dataset}/seed*/component_result.json")
                           if dataset!="rsna_pneumonia" else base.glob(f"{dataset}/seed*/component_result.json")):
            r = obj(path)
            seed = verify(r,path,True)
            names=("bbox_ap_50_95","bbox_ap_50","bbox_ap_75","rsna_mean_precision")
            add(path,scope,"box_detection",dataset,{k:r["metrics"][k] for k in names if k in r["metrics"]},
                seed=seed,protocol=r.get("task_protocol") or r["protocol"])
            counts[dataset] += 1

    for path in sorted(CORE.glob("bbbc038_official/seed*/component_result.json")):
        r = obj(path)
        seed = verify(r,path,True)
        if set(r["stages"]) != {"stage1","stage2"}:
            raise ValueError(f"Incomplete BBBC038 stages: {path}")
        for stage,row in r["stages"].items():
            add(path,"FM-ID","instance_segmentation","bbbc038-official",
                {"dsb_mean_precision":row["metrics"]["dsb_mean_precision"]},seed=seed,fold=stage,
                protocol=r["protocol"])
        counts["bbbc038_official"] += 1

    for path in sorted(CTC.glob("ctc/fold*/seed*/component_result.json")):
        r = obj(path)
        seed = verify(r,path,True)
        domains = r["domain_rows"]
        fold = int(path.parts[-3][4:])
        if (r["n_domains"],r["fold"]) != (4,fold) or len(domains)!=4 or not all(
            d["status"]=="VALID_COMPLETE" and int(d["ctc_metrics"]["Valid"])==1 for d in domains
        ):
            raise ValueError(f"Invalid CTC domains: {path}")
        metrics = {name:mean(d["ctc_metrics"][name] for d in domains) for name in ("TRA","SEG","DET")}
        for name, value in metrics.items():
            if abs(value-r["macro"][name])>1e-12:
                raise ValueError(f"CTC macro mismatch for {name}: {path}")
        add(path,"FM-ID","cell_tracking","ctc",metrics,seed=seed,fold=fold,protocol=r["protocol_id"])
        counts["ctc"] += 1

    for path in sorted(CORE.glob("nucls_qc/fold*/seed*/component_result.json")):
        r = obj(path)
        seed = verify(r,path,True)
        fold = int(path.parts[-3][4:])
        if r["fold"]!=fold or fold not in (2,3,4,5):
            raise ValueError(f"Unexpected NuCLS evaluation fold: {path}")
        metrics = {k:r["metrics"][k] for k in ("bbox_ap_50_95","detection_f1_iou50","matched_mask_dice_pooled")}
        add(path,"Fig3 supplement","nuclei_detection_segmentation","nucls_qc",metrics,seed=seed,fold=fold,
            protocol=r["protocol"])
        counts["nucls_qc"] += 1

    path=AUTHOR/"rsna_bone_age_test/component_result.json"
    if path.is_file():
        r=obj(path)
        verify(r,path)
        add(path,"Fig3 supplement","bone_age_regression","rsna-bone-age",
            {"mae_months":r["metrics"]["mae_months"]},protocol=r["protocol"])
        counts["rsna_bone_age"] += 1

    scheduler_path=EVAL/"official_7b_seeds_20261126/SCHEDULER_FINISHED.json"
    print(json.dumps(dict(rows=entries, receipts=dict(counts), scheduler=obj(scheduler_path),
                          scheduler_source=str(scheduler_path)),allow_nan=False))


def write_csv(name, rows):
    temp = REPORT / f".{name}.tmp"
    with temp.open("w", encoding="utf-8-sig", newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    temp.replace(REPORT/name)


def publish(data):
    rows=data["rows"]
    expected=dict(classification=25,regression=5,retrieval=7,segmentation=90,clustering=35,
                  detection_proxy=15,bccd=5,bbbc038_official=5,ctc=25,nucls_qc=20)
    scheduler=data["scheduler"]
    if any(data["receipts"].get(k)!=v for k,v in expected.items()) or not (
        scheduler["complete"]==scheduler["total"]==144 and not scheduler["failed"]
    ):
        raise ValueError(f"Coverage check failed: {data['receipts']}; {scheduler}")
    fields=("model","scope","task","dataset","budget","fold","metric","unit","label_version","protocol")
    groups=defaultdict(dict)
    for r in rows:
        k=tuple(r[f] for f in fields)
        if r["seed"] in groups[k]:
            raise ValueError(f"Duplicate receipt for {k} seed {r['seed']}")
        groups[k][r["seed"]]=r
    for k, v in groups.items():
        if set(v)!={None} and set(v)!=SEEDS:
            raise ValueError(f"Incomplete seed set for {k}: {set(v)}")

    summary=[]
    def summarize(k, entries, basis):
        values={i:r["value"] for i,r in entries.items()}
        ordered=list(values.values())
        summary.append(dict(zip(fields,k),aggregation=basis,mean=mean(ordered),
                            std=stdev(ordered) if len(ordered)>1 else None,
                            n_fits=len(ordered),n_seeds="" if set(values)=={None} else len(values),
                            **{f"seed{i}":values.get(i) for i in range(5)}))

    for k, v in sorted(groups.items()):
        summarize(k,v,"fixed_probe" if set(v)=={None} else "individual_split")
    aggregate=defaultdict(list)
    for k,v in groups.items():
        _,_,task,dataset,_,_,_,_,_,_=k
        if dataset in {"pannuke","ctc","nucls_qc","bbbc038-official"} and task!="detection_proxy":
            aggregate[k[:5]+k[6:9]].append(v)
    for k, members in sorted(aggregate.items()):
        target={"pannuke":(3,"mean_of_3_rotations"),"ctc":(5,"fold0-4 mean"),
                "nucls_qc":(4,"fold2-5 mean"),"bbbc038-official":(2,"stage1+stage2 mean")}[k[3]]
        if len(members)!=target[0]:
            raise ValueError(f"Wrong number of members for {k}")
        key=k[:5]+(target[1],)+k[5:]+("see per_seed.csv",)
        summarize(key,{i:{"value":mean(v[i]["value"] for v in members)} for i in SEEDS},
                  "equal_weight_within_seed")
    REPORT.mkdir(parents=True,exist_ok=True)
    write_csv("per_seed.csv",rows)
    write_csv("mean_std.csv",summary)
    status={k:v for k,v in data.items() if k!="rows"}
    status.update(model=MODEL, fp8=False, per_seed_metric_rows=len(rows), summary_rows=len(summary),
                  verified_utc=datetime.now(timezone.utc).isoformat(),
                  supplement_campaign_completed_utc=datetime.fromtimestamp(scheduler["time"],timezone.utc).isoformat())
    (REPORT/"status.json").write_text(json.dumps(status,indent=2)+"\n")
    print(f"Verified {len(rows)} metric records, {len(summary)} summary rows, {data['receipts']}")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("collect","publish"))
    if parser.parse_args().mode=="collect":
        collect()
    else:
        publish(json.load(sys.stdin))
