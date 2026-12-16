"""HXW formal-ID host admission using task-specific measured memory peaks."""

import importlib.util
from pathlib import Path


base_path = Path(__file__).with_name('unified_paper_host_admission_base.py')
spec = importlib.util.spec_from_file_location('_sbh_formal_host_admission_base', base_path)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
original_expected_peak = base.expected_peak


def expected_peak(entry):
    # The isolated S+/B/H+ global queue carries per-dataset reservations from
    # the completed hxw profiling campaign; this floor covers unprofiled cells.
    if entry == 'run_unified_paper_global.py':
        return 8 * base.GIB
    if entry in ('run_unified_paper_biodino_segmentation_cache.py',
                 'run_unified_paper_segmentation.py'):
        return 16 * base.GIB
    if entry in ('run_sbh_formal_retrieval_seed0.py',
                 'run_sbh_formal_hpa_retrieval_seed0.py',
                 'run_sbh_formal_rxrx1_seed0.py',
                 'run_sbh_formal_rxrx3_seed0.py'):
        return 8 * base.GIB
    if entry in ('run_unified_paper_retrieval.py', 'run_unified_paper_hpa_retrieval.py',
                 'run_unified_paper_rxrx1.py', 'run_unified_paper_rxrx3.py'):
        return 16 * base.GIB
    return original_expected_peak(entry)


base.expected_peak = expected_peak
launch_ready = base.launch_ready
reserve_for_current_command = base.reserve_for_current_command
