#!/usr/bin/env python3
"""Shared author-task gate for frozen FM and DINOv3 OOD comparisons."""
import argparse
import json
import subprocess
import sys

from unified_ood_task_protocol import ROOT, TASKS, TaskBlocked, admit


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=sorted(TASKS))
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, choices=range(5))
    parser.add_argument("--show-admission", action="store_true")
    parser.add_argument("--include-project-task", action="store_true")
    args = parser.parse_args()
    if args.seed is not None and args.task in {
        "rsna_bone_age_test", "cryo_structure", "cryo_quality",
        "cryo_pose_clustering", "pxct_synapse",
    }:
        parser.error(f"{args.task} is deterministic under its fixed samples and head; --seed would only duplicate the same evaluation")
    try:
        evidence = admit(args.task, None if args.show_admission else args.model)
    except (TaskBlocked, FileNotFoundError, KeyError, ValueError) as error:
        print(f"OOD_TASK_BLOCKED: {error}", file=sys.stderr)
        return 75
    print(json.dumps(evidence, indent=2), flush=True)
    if args.show_admission:
        return 0
    spec = TASKS[args.task]
    if args.task == "film_age":
        if not args.include_project_task:
            parser.error('FILM age is supplemental; use --include-project-task explicitly')
        command = [sys.executable, str(ROOT / "scripts" / spec["runner"]), "--model", args.model, "--project-defined"]
    elif args.task == "bbbc041_detection":
        if args.seed is None:
            parser.error("BBBC041 detection requires --seed 0..4")
        command = [sys.executable, str(ROOT / "scripts" / spec["runner"]), "--model", args.model,
                   "--dataset", "bbbc041", "--seed", str(args.seed), "--author-task-v1"]
    elif args.task == 'film_spend_reconstruction':
        if args.seed is not None:
            parser.error('FILM reconstruction runs all five seeds with one shared frozen feature cache; omit --seed')
        command = [sys.executable, str(ROOT / 'scripts' / spec['runner']), '--model', args.model]
    elif args.task == 'rsna_pneumonia_detection':
        if args.seed is None:
            parser.error('RSNA detection requires --seed 0..4')
        command = [sys.executable, str(ROOT / 'scripts' / spec['runner']), '--model', args.model, '--seed', str(args.seed)]
    else:
        command = [sys.executable, str(ROOT / "scripts" / spec["runner"]), "--model", args.model, "--task", args.task]
    return subprocess.call(command)


if __name__ == "__main__":
    raise SystemExit(main())
