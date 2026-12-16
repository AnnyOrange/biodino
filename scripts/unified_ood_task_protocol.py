"""Publisher tasks and explicit shared FM adaptations; no source-ID proxies."""
from __future__ import annotations
import hashlib
import json
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "outputs/02_eval_inputs/ood_author_v2"
OUT = ROOT / "outputs/02_eval_runs/unified_paper"
PROTOCOL = "ood-author-task-frozen-fm-v2"
TASKS = {
 "film_spend_reconstruction": dict(kind="author_self_supervised_reconstruction",target="FILM hyperspectral denoising with author SPEND noisy-pair supervision",manifest=INPUTS/"film_spend.json",runner="run_unified_paper_film_spend.py",source="https://doi.org/10.1038/s41592-026-03090-1",note="Published126-band raw example and exact author self-permutation/patch preprocessing. Shared frozen spatial encoder and linear reconstruction head; within-image validation, no released independent clean test and no clean-reference PSNR/SSIM claim."),
 "rsna_bone_age_test": dict(kind="official_test_shared_probe", target="bone age in months", manifest=INPUTS/"rsna_bone_age.json", runner="run_ood_author_probe.py", source="https://doi.org/10.1007/s00247-023-05789-1", note="Original 200-case test labels redistributed by Deeplasia authors; image-only fixed Ridge.", counts={"train":12611,"official_validation":1425,"official_test":200}),
 "rsna_pneumonia_detection": dict(kind="official_test_shared_detector",target="opacity bounding boxes",manifest=INPUTS/"rsna_pneumonia.json",runner="run_unified_paper_rsna.py",source="https://www.kaggle.com/c/rsna-pneumonia-detection-challenge/overview/evaluation",note="All official stage2 members; internal validation from train. Published metric reimplementation; server-code parity not asserted."),
 "cryo_structure": dict(kind="author_test_representation",target="structural-origin top1 nearest-neighbor accuracy",manifest=INPUTS/"cryo_genuine.json",runner="run_ood_author_probe.py",source="https://doi.org/10.1038/s41592-025-02916-8",note="Four genuine author projects, all 320000 particles. Exclude self; shared cosine distance and frozen-encoder preprocessing are explicit adaptations."),
 "cryo_quality": dict(kind="author_test_representation",target="author quality-tier top1 nearest-neighbor accuracy",manifest=INPUTS/"cryo_genuine.json",runner="run_ood_author_probe.py",source="https://doi.org/10.1038/s41592-025-02916-8",note="Author scores.json mapped through released 2D classes; low<0.3, high>0.7. Same particles and neighbors as structure task."),
 "cryo_pose_clustering": dict(kind="author_test_representation",target="per-simulated-dataset pose-class top1 1-NN accuracy",manifest=INPUTS/"cryo_pose.json",runner="run_ood_author_probe.py",source="https://doi.org/10.1038/s41592-025-02916-8",note="Twelve author-simulated datasets, 24,000 particles each. EMD-4608 labels are used directly; labels for the other 11 sets are reconstructed from the released EMD-4608 pose-angle mapping and must match the author's 12 x 2,000 sampling quota. This reconstruction is disclosed; the separate CryoWizard K-means module is not substituted for the paper's 1-NN score."),
 "pxct_synapse": dict(kind="author_task_project_probe_split",target="four-level synapse confidence on matched native PXCT ROIs",manifest=INPUTS/"pxct_synapse.json",runner="run_ood_author_probe.py",source="https://doi.org/10.1038/s41592-025-02891-0",note="269 fully scored author ROIs; reproduce human confusion. FM leave-one-specimen-out split is project-defined because no author model split exists."),
 "bbbc041_detection": dict(kind="author_test_project_metric",target="seven-category cell bounding boxes",runner="run_unified_paper_native_detection.py",dataset="bbbc041",source="https://bbbc.broadinstitute.org/BBBC041",note="Official 120-image test; internal validation from official train. COCO AP is the shared comparison metric, not an author scorer."),
 "film_age": dict(kind="project_supplement",target="biological-group age classification",manifest=ROOT/"outputs/02_eval_inputs/formal_v4/film_fixed_manifest.json",runner="run_unified_paper_film.py",source="https://doi.org/10.1038/s41592-026-03090-1",note="FILM is a microscopy assay, not a released age-classification benchmark. Excluded from official-task main table."),
}
class TaskBlocked(RuntimeError):
 pass

def _sha256(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def admit(task, model=None):
 if task not in TASKS:raise TaskBlocked(f"Unknown OOD author task: {task}")
 spec=TASKS[task]
 if model:
  config=json.loads((OUT/'config.json').read_text())
  matched=[m for m in config['models'] if m['model']==model]
  if len(matched)!=1:raise TaskBlocked(f"Unknown or ambiguous model: {model}")
  pause_path=OUT/'USER_FM_OOD_PAUSED.json'
  if matched[0]['kind']=='fm' and pause_path.exists():
   state=json.loads(pause_path.read_text())
   allowed=(state.get('status')=='USER_RESUMED_SCOPED' and
       state.get('protocol')==PROTOCOL and task in state.get('tasks',[]))
   if not allowed:raise TaskBlocked('FM OOD is paused by USER_FM_OOD_PAUSED.json')
 evidence={k:spec[k] for k in ('kind','target','source','note')}
 evidence.update(task=task,protocol=PROTOCOL)
 if task=='bbbc041_detection':
  entry=json.loads((OUT/'native_detection_config.json').read_text())['manifests']['bbbc041']
  path=Path(entry['path'])
  if _sha256(path)!=entry['sha256']:raise TaskBlocked('BBBC041 frozen manifest changed')
  manifest=json.loads(path.read_text());evidence.update(_check_bbbc041(manifest))
 else:
  path=spec['manifest'];manifest=json.loads(path.read_text())
  for source,digest in manifest.get('source_hashes',{}).items():
   if _sha256(source)!=digest:raise TaskBlocked(f'Annotation changed: {source}')
  if task=='film_spend_reconstruction':
   if manifest['official_test'] is not None or manifest['pairing']!={'axis':0,'n_train':461,'n_val':51,'seed':0}:raise TaskBlocked('FILM author pairing or evaluation scope changed')
   if manifest['author_training']['epochs']!=100 or manifest['author_training']['steps_per_epoch']!=20:raise TaskBlocked('FILM author optimization budget changed')
   evidence.update(pairing=manifest['pairing'],official_test=None,evaluation_scope=manifest['evaluation_scope'])
  elif task=='cryo_pose_clustering':
   expected=['EMD-0097','EMD-10102','EMD-10847','EMD-16651','EMD-24057','EMD-24823','EMD-26062','EMD-27990','EMD-29879','EMD-41856','EMD-4608','EMD-9648']
   if [d['dataset'] for d in manifest['datasets']]!=expected:raise TaskBlocked('Cryo pose dataset population/order differs from the author release')
   if len(manifest['records'])!=288000:raise TaskBlocked('Cryo pose benchmark must contain 12 x 24,000 author-selected particles')
   reconstruction=manifest.get('label_reconstruction',{})
   if reconstruction.get('anchor_dataset')!='EMD-4608' or 'ExtraTreesClassifier(n_estimators=500, random_state=0)' not in reconstruction.get('method',''):
    raise TaskBlocked('Cryo pose label reconstruction provenance is missing or changed')
   for d in manifest['datasets']:
    rows=[r for r in manifest['records'] if r['dataset']==d['dataset']]
    counts=Counter(r['pose_class'] for r in rows)
    if len(rows)!=24000 or sorted(counts.values())!=[2000]*12:raise TaskBlocked(f"{d['dataset']}: expected 12 pose classes x 2,000 particles")
    if set(counts) not in (set(range(12)),set(range(1,13))):raise TaskBlocked(f"{d['dataset']}: unexpected pose-class IDs")
    if _sha256(d['particles'])!=d['particles_sha256']:raise TaskBlocked('Cryo pose particle table changed')
    if _sha256(d['pose_metadata'])!=d['pose_metadata_sha256']:raise TaskBlocked('Cryo pose angle metadata changed')
    if d['dataset']=='EMD-4608' and _sha256(d['label_source'])!=d['label_source_sha256']:
     raise TaskBlocked('Cryo pose author label source changed')
    for stack in d['stacks']:
     if Path(stack['path']).stat().st_size!=stack['size']:raise TaskBlocked('Cryo pose particle stack changed')
   evidence.update(n_datasets=12,n_particles=288000,classes_per_dataset=12,particles_per_class=2000,
       label_reconstruction=reconstruction,
       reconstructed_datasets={d['dataset']:{'method':d['pose_label_origin'],'quota_reassignments':len(d['quota_reassignments'])} for d in manifest['datasets']},
       scoring='per-dataset author k=1 nearest-neighbor pose accuracy; macro mean over 12 datasets')
  elif task.startswith('cryo_'):
   if [p['project'] for p in manifest['projects']]!=['10535','11043','11387','11388']:raise TaskBlocked('Author genuine projects changed')
   for project in manifest['projects']:
    if project['n_particles']!=80000:raise TaskBlocked('Author particle population changed')
    for source,key in [('particles','particles_sha256'),('quality_scores','quality_sha256')]:
     if _sha256(project[source])!=project[key]:raise TaskBlocked('Cryo author metadata changed')
    for stack in project['stacks']:
     if Path(stack['path']).stat().st_size!=stack['size']:raise TaskBlocked('Cryo particle stack changed')
   evidence['n_particles']=320000
  elif task=='film_age':
   if manifest.get('official') is not False:raise TaskBlocked('FILM must remain supplemental')
   groups={s:{manifest['records'][i]['group_id'] for i in ids} for s,ids in manifest['splits'].items()}
   if any(groups[a]&groups[b] for a,b in [('train','val'),('train','test'),('val','test')]):raise TaskBlocked('FILM group leakage')
  else:
   records=manifest['records'];ids=[str(r['sample_id']) for r in records]
   if len(set(ids))!=len(ids):raise TaskBlocked('Duplicate author sample')
   if task=='pxct_synapse':
    if dict(Counter(r['group_id'] for r in records))!={'C319':240,'Y357':29}:raise TaskBlocked('PXCT author population changed')
    for r in records:
     if _sha256(r['path'])!=r['input_sha256']:raise TaskBlocked('PXCT native ROI changed')
   else:
    counts=dict(Counter(r['split'] for r in records));evidence['split_counts']=counts
    if spec.get('counts') and counts!=spec['counts']:raise TaskBlocked('Publisher split count changed')
    if task=='rsna_bone_age_test':
     if manifest['primary_split']!='official_test':raise TaskBlocked('Bone age must use test')
     if _sha256(manifest['label_paths'][-1])!=manifest['label_provenance']['sha256']:raise TaskBlocked('Bone test labels changed')
    if task=='rsna_pneumonia_detection' and (counts['test']!=3000 or counts['train']+counts['val']!=26684):raise TaskBlocked('RSNA publisher population changed')
 evidence.update(manifest=str(path),manifest_sha256=_sha256(path))
 return evidence


def _check_bbbc041(manifest: dict) -> dict:
    records = manifest["records"]
    ids = [str(r["sample_id"]) for r in records]
    if len(ids) != len(set(ids)):
        raise TaskBlocked("BBBC041 duplicate source image")
    counts = Counter(r["split"] for r in records)
    if dict(counts) != {"train": 1087, "val": 121, "test": 120}:
        raise TaskBlocked(f"BBBC041 split changed: {dict(counts)}")
    if len(manifest["classes"]) != 7 or "difficult" not in [x.lower() for x in manifest["classes"]]:
        raise TaskBlocked("BBBC041 released difficult category is missing")
    if manifest["metric_source"] != "ESTABLISHED_CONVENTION":
        raise TaskBlocked("BBBC041 COCO AP must remain a project metric")
    if any((r["split"] == "test") != (r["source_split"] == "test") for r in records):
        raise TaskBlocked("BBBC041 publisher test membership changed")
    return {"split_counts": dict(counts), "classes": manifest["classes"]}
