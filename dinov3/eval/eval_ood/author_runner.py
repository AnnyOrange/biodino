"""DINOv3 entrypoint to the common author-task OOD implementation."""
import argparse
import json
import os
from pathlib import Path
import sys


def main():
    root=Path(__file__).resolve().parents[3]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',required=True)
    args,remaining=parser.parse_known_args()
    models=json.loads((root/'outputs/02_eval_runs/unified_paper/config.json').read_text())['models']
    matches=[m for m in models if m['model']==args.model and m['kind']=='biodino']
    if len(matches)!=1:parser.error('Select a registered DINOv3 model; FM models use the shared author-task runner directly')
    entry=root/'scripts/run_unified_ood_author_task.py'
    os.execv(sys.executable,[sys.executable,str(entry),'--model',args.model,*remaining])

if __name__=='__main__':main()
