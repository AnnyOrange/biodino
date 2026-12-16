#!/usr/bin/env python3
"""FM-only alias for the same author-task implementation used by DINOv3."""
import argparse
import json
import os
from pathlib import Path
import sys

def main():
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',required=True)
    args,remaining=parser.parse_known_args()
    models=json.loads((root/'outputs/02_eval_runs/unified_paper/config.json').read_text())['models']
    if len([m for m in models if m['model']==args.model and m['kind']=='fm'])!=1:
        parser.error('Select a registered FM model')
    os.execv(sys.executable,[sys.executable,str(root/'scripts/run_unified_ood_author_task.py'),'--model',args.model,*remaining])

if __name__=='__main__':main()
