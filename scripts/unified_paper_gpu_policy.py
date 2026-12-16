"""User-reserved devices are excluded from every campaign scheduling path."""
import json
import time
from pathlib import Path
OUT=Path(__file__).resolve().parents[1]/'outputs/02_eval_runs/unified_paper'
_CACHE={}

def cached_policy(name):
    path=OUT/name;now=time.monotonic();prior=_CACHE.get(path)
    if prior is not None and now-prior[0]<5:return prior[1]
    try:data=json.loads(path.read_text())
    except FileNotFoundError:data={}
    _CACHE[path]=(now,data)
    return data

def worker_disabled(ident):
    return ident in cached_policy('disabled_worker_slots.json')

DEEP_CAD_SCALE_SLOTS = {
    0: 'scale_seed_id31_deepcad_gpu0',
    2: 'scale_seed_id31_deepcad_gpu2',
    3: 'scale_seed_id31_deepcad_gpu3',
}
DEEP_CAD_SCALE_MODELS = {
    'biodino_1pb_seed1_ck4999', 'biodino_1pb_seed2_ck3499',
    'biodino_100tb_seed1_ck7999', 'biodino_100tb_seed3_ck5999',
}


def deepcad_scale_slot(host, gpu, slot, job):
    return (host == 'deepcad' and int(gpu) in DEEP_CAD_SCALE_SLOTS and
            slot == DEEP_CAD_SCALE_SLOTS[int(gpu)] and
            job is not None and job.get('model') in DEEP_CAD_SCALE_MODELS)


def fm_author_ood_slot(host, gpu, slot, job=None):
    policy = cached_policy('gpu_exclusions.json')
    entry = next((item for item in policy.get('fm_author_ood_workers', [])
                  if item.get('host') == host and item.get('gpu') == int(gpu) and
                  item.get('slot') == slot), None)
    if entry is None:
        return False
    if job is None:
        return True
    if (job.get('queue_scope') != 'ood_author_task_v2' or
            job.get('model_kind') != 'fm' or
            job.get('task') not in entry.get('tasks', ())):
        return False
    return job.get('entrypoint') in entry.get('entrypoints', ())


def fm_priority_slot(host, gpu, slot, job=None):
    policy = cached_policy('gpu_exclusions.json')
    entry = next((item for item in policy.get('fm_priority_workers', [])
                  if item.get('host') == host and item.get('gpu') == int(gpu) and
                  item.get('slot') == slot), None)
    if entry is None:
        return False
    if job is None:
        return True
    if job.get('entrypoint') != entry.get('entrypoint', 'run_unified_paper_ctc.py') or \
            job.get('task') != entry.get('task', 'cell_tracking'):
        return False
    models = {item['model'] for item in cached_policy('config.json').get('models', [])
              if item.get('kind') == 'fm'}
    return job.get('model') in models


def excluded(host,gpu,slot=None,job=None):
    if (fm_author_ood_slot(host, gpu, slot, job) or
            fm_priority_slot(host, gpu, slot, job) or
            (host == 'deepcad' and int(gpu) in DEEP_CAD_SCALE_SLOTS and
         slot == DEEP_CAD_SCALE_SLOTS[int(gpu)] and job is None) or
            deepcad_scale_slot(host,gpu,slot,job)):
        return False
    # Pending queues can inspect thousands of tasks in a pass. Reading this
    # shared NFS file for every candidate creates a metadata storm. New child
    # processes still read fresh policy at their own admission boundary.
    policy=cached_policy('gpu_exclusions.json')
    if any(host.startswith(prefix) for prefix in policy.get('disabled_host_prefixes', [])):
        return True
    return int(gpu)in policy.get('hosts',{}).get(host,{}).get('gpus',[])
