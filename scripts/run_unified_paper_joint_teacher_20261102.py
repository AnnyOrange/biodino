"""Scientific child alias recognizable by shared host-RAM process accounting.

Queue workers use run_joint_teacher_eval_20261102.py; only evaluated children
have the run_unified_paper prefix, so idle workers reserve no phantom RAM.
"""
from run_joint_teacher_eval_20261102 import main

if __name__ == '__main__':
    main()
