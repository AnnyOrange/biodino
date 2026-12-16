#!/usr/bin/env python3
"""Compatibility entrypoint: official 200-case bone-age test, shared FM/DINOv3."""
import argparse
import os
import sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True)
    p.add_argument('--author-task-v1',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args()
    runner=Path(__file__).with_name('run_ood_author_probe.py')
    os.execv(sys.executable,[sys.executable,str(runner),'--model',a.model,'--task','rsna_bone_age_test'])

if __name__=='__main__':main()
