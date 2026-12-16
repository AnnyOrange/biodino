"""Merge and reorganize the S+ recipe-search reports into outputs/00_reports/splus_recipe_search/.

Snapshots of the same experiment are merged into one table with a `source` column; when the same
record (identity columns) appears in several snapshots, the most final snapshot wins and the older
value is dropped (counted in the README). Result directories are moved unchanged.
Run with --apply to execute; default is a dry run.
"""
import argparse
import csv
import json
import shutil
from pathlib import Path

csv.field_size_limit(10 ** 9)
REPO = Path(__file__).resolve().parents[1]
REPORTS = REPO / 'outputs/00_reports'
ROOT = REPORTS / 'splus_recipe_search'

MOVES = {  # old name -> new relative path
    'SPLUS_BASE_AND_POSTTRAIN_REPORT_20260716.md': 'reports/SPLUS_BASE_AND_POSTTRAIN_REPORT.md',
    'SPLUS_SWEETSPOT_LOCAL_README_20260714.md': 'reports/SPLUS_SWEETSPOT_LOCAL_README.md',
    'SPLUS_SWEETSPOT_TASKWISE_AUDIT_20260716.md': 'reports/SPLUS_SWEETSPOT_TASKWISE_AUDIT.md',
    'splus_hparam_summary.csv': 'tables/splus_hparam_summary.csv',
    'splus_e15_nonseg_compact_comparison.csv': 'tables/splus_e15_nonseg_compact_comparison.csv',
    'splus_group1_classification_20260716': 'base_recipes/group1_classification',
    'splus_segmentation_audit_20260716': 'base_recipes/segmentation_audit',
    'splus_task_family_tables_20260716': 'base_recipes/task_family_tables',
    's6_best_n_protocol_20260813': 's6_extensions/best_n_protocol',
    's6_eval_saturation_20260809': 's6_extensions/eval_saturation',
    's6_scaling_multihost_monitor_20260804': 's6_extensions/scaling_multihost_monitor',
    's6_sweetspot_scaling_20260804': 's6_extensions/sweetspot_scaling',
    's6_sweetspot_scaling_e15_20260809': 's6_extensions/sweetspot_scaling_e15',
    's6_unified_eval_scheduler_20260809': 's6_extensions/unified_eval_scheduler',
    's6b_fixed1m_full_compute_scaling_20260723': 's6_extensions/s6b_fixed1m_full_compute_scaling',
    'splus_final_20260722': 'final_and_scaling/final',
    'splus_final_alpha_cd_seed0_20260724': 'final_and_scaling/final_alpha_cd_seed0',
    'splus_final_matched_b64_20260722': 'final_and_scaling/final_matched_b64',
    'splus_fixed1m_full_compute_scaling_20260723': 'final_and_scaling/fixed1m_full_compute_scaling',
    'splus_fixed_compute_scaling_20260722': 'final_and_scaling/fixed_compute_scaling',
    'splus_compute_scaling_separate_20260723': 'final_and_scaling/compute_scaling_separate',
    'splus_bl_fixed_compute_data_scaling_20260810': 'final_and_scaling/bl_fixed_compute_data_scaling',
    'splus_bl_fixed_pass_data_scaling_20260810': 'final_and_scaling/bl_fixed_pass_data_scaling',
    'splus_module_ablation_20260723': 'final_and_scaling/module_ablation',
    'splus_raw_vs_interp_matched_b64_20260723': 'final_and_scaling/raw_vs_interp_matched_b64',
    'splus_ck8199_seed_repro_20260722': 'final_and_scaling/ck8199_seed_repro',
}
# merged CSV tables: target -> sources ordered oldest -> most final
SWEETSPOT_ID = ('result_path',)  # unique per row in every snapshot
SCREEN_ID = ('candidate', 'checkpoint', 'task', 'dataset', 'metric')
MERGES = {
    'tables/splus_sweetspot_results_merged.csv': (SWEETSPOT_ID, [
        'splus_e15_nonseg_results_summary.csv', 'splus_sweetspot_results_summary.csv',
        'splus_sweetspot_after_dense_retry_results_summary.csv',
        'splus_sweetspot_fullseg_complete_results_summary.csv', 'splus_m1_live_results_summary.csv',
        'splus_sweetspot_live_results_summary.csv']),
}
SCREENS = {  # merged screen dir -> source dirs ordered oldest -> most final
    'screens/s7_s8_objective_proxy': ['s7_objective_proxy_live', 's7_s8_objective_proxy_live'],
    'screens/s8_seed_validation': ['s8_seed_validation_live', 's8_seed_validation_strict4',
                                   's8_seed_validation_final'],
    'screens/s8_realgb_gram': ['s8_realgb_gram_curve_20260714', 's8_realgb_gram_strict255_20260714'],
    'screens/s10_fino': ['s10_fino_curve_20260714', 's10_fino_vs_prior_winners_20260714',
                         's10_fino_strict255_20260714'],
    'screens/s11_s12_sigreg_schedule_aug': ['s11_s12_partial127_vs_sigreg_20260714',
                                            's11_s12_strict255_final_20260714'],
}


VALUE_COLUMNS = ('metric_value', 'value')


def merge_tables(sources, identity, target, apply):
    merged, header, dropped = {}, [], 0
    for src in sources:
        with open(src) as f:
            reader = csv.DictReader(f)
            for c in reader.fieldnames:
                if c not in header:
                    header.append(c)
            for r in reader:
                key = tuple(r.get(c, '') for c in identity)
                if key in merged:
                    old = merged[key]
                    if any(c in r and old.get(c) != r[c] for c in VALUE_COLUMNS):
                        dropped += 1  # same record, different measured value: older one superseded
                merged[key] = dict(r, source=src.name)  # later (more final) snapshot wins
    if apply:
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, 'w', newline='') as f:
            w = csv.DictWriter(f, header + ['source'], restval='')
            w.writeheader()
            w.writerows(merged.values())
    return len(merged), dropped


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--apply', action='store_true')
    a = p.parse_args()
    log = dict(moves={}, merges={})
    for old, new in MOVES.items():
        src, dst = REPORTS / old, ROOT / new
        assert src.exists() and not dst.exists(), (src, dst)
        log['moves'][old] = new
        if a.apply:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
    for new, (identity, olds) in MERGES.items():
        rows, dropped = merge_tables([REPORTS / o for o in olds], identity, ROOT / new, a.apply)
        log['merges'][new] = dict(sources=olds, rows=rows, superseded_values_dropped=dropped)
    for new, olds in SCREENS.items():
        info = dict(sources=olds)
        for name in ('details.csv', 'summary.csv'):
            ident = SCREEN_ID if name == 'details.csv' else None
            files = [REPORTS / o / name for o in olds]
            if ident is None:  # summaries are per-source aggregates: keep all, tagged
                with open(files[0]) as f:
                    ident = tuple(csv.DictReader(f).fieldnames) + ('__source__',)
                rows, dropped = 0, 0
                if a.apply:
                    (ROOT / new).mkdir(parents=True, exist_ok=True)
                    header, out = [], []
                    for fp in files:
                        with open(fp) as f:
                            rd = csv.DictReader(f)
                            header += [c for c in rd.fieldnames if c not in header]
                            out += [dict(r, source=fp.parent.name) for r in rd]
                    with open(ROOT / new / name, 'w', newline='') as f:
                        w = csv.DictWriter(f, header + ['source'], restval='')
                        w.writeheader()
                        w.writerows(out)
                    rows = len(out)
                info[name] = dict(rows=rows)
            else:
                rows, dropped = merge_tables(files, ident, ROOT / new / name, a.apply)
                info[name] = dict(rows=rows, superseded_values_dropped=dropped)
        log['merges'][new] = info
    if a.apply:
        for olds in [m[1] for m in MERGES.values()]:
            for o in olds:
                (REPORTS / o).unlink()
        for olds in SCREENS.values():
            for o in olds:
                shutil.rmtree(REPORTS / o)
        (ROOT / 'reorganize_log.json').write_text(json.dumps(log, indent=1))
    print(json.dumps(log, indent=1))


if __name__ == '__main__':
    main()
