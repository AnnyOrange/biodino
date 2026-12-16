#!/usr/bin/env python3
"""Prepare publisher members and labels for shared FM/DINOv3 author tasks.

Downloads only missing source annotations and PXCT native annotated cuboids.
Never selects examples by model scores. Existing manifests are immutable.
"""
from __future__ import annotations
import argparse
import collections
import csv
import hashlib
import importlib.util
import json
import math
import hashlib
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = Path('/mnt/huawei_deepcad/benchmark/ood')
OUT = ROOT / 'outputs/02_eval_inputs/ood_author_v2'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, allow_nan=False) + '\n'
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f'Frozen manifest changed: {path}; create a new version')
        return
    temp = path.with_suffix('.tmp')
    temp.write_text(payload)
    temp.replace(path)


def balance_pose_labels(probabilities, class_ids, per_class=2000, max_reassigned_fraction=0.001):
    """Apply the paper's fixed per-class sample quota with minimal probability loss."""
    probabilities=np.asarray(probabilities,dtype=np.float64)
    labels=np.asarray(class_ids,dtype=np.int64).copy()
    n_classes=probabilities.shape[1]
    if probabilities.shape!=(len(labels),n_classes) or len(labels)!=n_classes*per_class:
        raise ValueError('Pose class probabilities do not match the released population')
    counts=np.bincount(labels,minlength=n_classes)
    moves=[]
    while np.any(counts!=per_class):
        over=np.flatnonzero(counts>per_class);under=np.flatnonzero(counts<per_class)
        best=None
        for source in over:
            rows=np.flatnonzero(labels==source)
            losses=probabilities[rows[:,None],source]-probabilities[rows[:,None],under[None,:]]
            row_pos,dest_pos=np.unravel_index(np.argmin(losses),losses.shape)
            candidate=(float(losses[row_pos,dest_pos]),int(rows[row_pos]),int(source),int(under[dest_pos]))
            if best is None or candidate<best:best=candidate
        loss,row,source,dest=best
        labels[row]=dest;counts[source]-=1;counts[dest]+=1
        moves.append(dict(row=row,from_class=source,to_class=dest,probability_loss=loss))
        if len(moves)>len(labels)*max_reassigned_fraction:
            raise ValueError(f'Pose label balance requires too many changes: {len(moves)}/{len(labels)}')
    return labels,moves


def download(url, path, expected=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temp = path.with_suffix(path.suffix + '.partial')
        subprocess.run(['curl', '-fL', '--retry', '3', '--max-time', '240', '-sS', url, '-o', str(temp)], check=True)
        if expected and sha(temp) != expected:
            raise ValueError(f'Download checksum differs: {path.name}')
        temp.replace(path)
    if expected and sha(path) != expected:
        raise ValueError(f'Source checksum differs: {path.name}')
    return path


def bone_age():
    # Research authors redistribute the original 200-case competition labels.
    commit = 'b010cff8693f64712e65dfba2c817438f2da09f5'
    url = f'https://raw.githubusercontent.com/aimi-bonn/Deeplasia/{commit}/data/rsna_test.csv'
    table = download(url, OUT/'sources/rsna_test.csv', '69e6c73a9f2c5c2f90b6171d8c30f149c04a87f06b79641a0254d17cd40c9743')
    oldpath = ROOT/'outputs/02_eval_inputs/formal_v4/rsna_bone_age_manifest.json'
    old = json.loads(oldpath.read_text())
    root = DATA/'ood_regression/datasets/RSNA_Bone_Age/extracted'
    images = {p.name: p for p in root.glob('boneage-test-dataset/**/*.png')}
    rows = list(csv.DictReader(table.open()))
    if len(rows) != 200 or {r['image_ID'] for r in rows} != set(images):
        raise ValueError('The released 200 test labels and images are not one-to-one')
    records = old['records'] + [dict(sample_id=Path(r['image_ID']).stem,
        group_id=Path(r['image_ID']).stem, path=str(images[r['image_ID']]),
        split='official_test', age_months=float(r['bone_age']), sex=r['sex']) for r in rows]
    if len({r['sample_id'] for r in records}) != len(records):
        raise ValueError('Bone-age official populations overlap')
    save(OUT/'rsna_bone_age.json', dict(protocol='rsna-bone-age-official-test-ridge-v2',
        records=records, split_counts=dict(collections.Counter(r['split'] for r in records)),
        metric='MAE months', primary_split='official_test',
        label_paths=old['label_paths']+[str(table)],
        label_provenance=dict(url=url,sha256=sha(table),redistributed_by='Deeplasia research authors',
            paper='https://doi.org/10.1007/s00247-023-05789-1',source_population='Original RSNA 200-case test'),
        probe=old['probe'],grouping=old['grouping'],source_manifest_sha256=sha(oldpath)))


def pneumonia():
    from dinov3.eval.bio_detection.rsna import build_manifest
    save(OUT/'rsna_pneumonia.json', build_manifest(DATA/'ood_detection/datasets/RSNA_Pneumonia', official_training_population=True))


def cryo():
    root = DATA/'cryo_em_foundation_model/extracted'
    projects = []
    for project in ['10535', '11043', '11387', '11388']:
        directory = root/project
        files = sorted(directory.glob('*_020_particles.cs'))
        if len(files) != 1:
            raise ValueError(f'Expected one released particle table: {project}')
        cs = np.load(files[0], allow_pickle=False)
        if len(cs) != 80000 or len(np.unique(cs['uid'])) != 80000:
            raise ValueError(f'{project}: publisher 80,000-particle population differs')
        scores = json.loads((directory/'scores.json').read_text())
        if not set(map(str, np.unique(cs['alignments2D/class']))) <= set(scores):
            raise ValueError(f'{project}: author quality assignment missing')
        stacks = []
        for blob in np.unique(cs['blob/path']):
            name = blob.decode() if isinstance(blob, bytes) else str(blob)
            path = directory/'restack'/Path(name).name
            if not path.exists():
                raise FileNotFoundError(path)
            from dinov3.eval.eval_ood.datasets import _mrc_is_complete
            if not _mrc_is_complete(path):
                raise ValueError(f'Truncated publisher particle stack: {path}')
            stacks.append(dict(path=str(path),size=path.stat().st_size))
        projects.append(dict(project=project,particles=str(files[0]),particles_sha256=sha(files[0]),
            quality_scores=str(directory/'scores.json'),quality_sha256=sha(directory/'scores.json'),
            n_particles=80000,stacks=stacks))
    save(OUT/'cryo_genuine.json',dict(protocol='cryo-ief-genuine-test-top1-v2',projects=projects,
        n_particles=320000,split='author_test',train_split=None,
        source='https://zenodo.org/records/17066297',
        paper='https://doi.org/10.1038/s41592-025-02916-8',
        methods='https://doi.org/10.1101/2024.11.04.621604',
        structure_label='EMPIAR structural origin, as Figure 2',
        quality_label='Author class-average quality score; <0.3 low, >0.7 high, otherwise medium',
        metric='Top1 nearest-neighbor accuracy on author test; exclude query itself',
        distance='cosine on normalized frozen embedding, shared across models',
        distance_origin='Explicit shared implementation choice; article does not specify distance',
        preprocessing='Full particle field resized to224; per-particle min/max float32 then published encoder normalization; no stochastic augmentation',
        preprocessing_origin='Shared frozen-FM adaptation, not an assertion of bit-identical Cryo-IEF preprocessing'))


def cryo_pose():
    """Prepare the authors' 12 simulated pose-classification datasets."""
    root=DATA/'cryo_em_foundation_model/pose_simulated/extracted'
    archive=DATA/'cryo_em_foundation_model/archives/12_simulated_datasets_author_17066236_full_20261104.zip'
    expected_md5='5f788e5d73dccf8d4b97efb5f4f3041f'
    expected=['EMD-0097_J38','EMD-10102_J896','EMD-10847_J898','EMD-16651_J897',
        'EMD-24057_J899','EMD-24823_J895','EMD-26062_J902','EMD-27990_J900',
        'EMD-29879_J52','EMD-41856_J54','EMD-4608_J8','EMD-9648_J35']
    archive.parent.mkdir(parents=True,exist_ok=True)
    if not archive.exists() or archive.stat().st_size != 42933350622:
        partial=archive.with_suffix(archive.suffix+'.partial')
        subprocess.run(['curl','-fL','--retry','5','--retry-delay','5','-C','-',
            'https://zenodo.org/records/17066236/files/12_simulated_datasets.zip?download=1',
            '-o',str(partial)],check=True)
        if partial.stat().st_size != 42933350622:
            raise ValueError(f'Cryo pose archive size mismatch: {partial.stat().st_size}')
        partial.replace(archive)
    digest=hashlib.md5()
    with archive.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
    if digest.hexdigest()!=expected_md5:raise ValueError('Cryo pose archive MD5 differs from Zenodo')
    if not root.exists():
        import zipfile
        root.parent.mkdir(parents=True,exist_ok=True)
        staging=root.with_name(root.name+'.extracting')
        if staging.exists():
            raise FileExistsError(f'Incomplete extraction requires inspection: {staging}')
        with zipfile.ZipFile(archive) as z:
            z.extractall(staging)
        if all((staging/name).is_dir() for name in expected):
            staging.rename(root)
        else:
            extracted=staging/'12_simulated_datasets'
            if not extracted.is_dir():
                candidates=[p for p in staging.iterdir() if p.is_dir()]
                if len(candidates)!=1:raise ValueError('Unexpected Cryo pose archive layout')
                extracted=candidates[0]
            extracted.rename(root)
            staging.rmdir()
    records=[];datasets=[]
    from sklearn.ensemble import ExtraTreesClassifier
    anchor_dir=root/'EMD-4608_J8'
    anchor_cs=np.load(anchor_dir/'J8_passthrough_particles.cs',allow_pickle=False)
    anchor_restack=np.load(anchor_dir/'restacked_particles.cs',allow_pickle=False)
    anchor_labels=np.asarray(json.loads((anchor_dir/'labels_for_clustering.json').read_text()))
    if len(anchor_labels)!=24000 or not np.array_equal(anchor_cs['uid'],anchor_restack['uid']):
        raise ValueError('EMD-4608 pose labels, restack rows, and CryoSPARC UIDs do not align')
    if anchor_labels.dtype.kind not in 'iu' or set(np.unique(anchor_labels).tolist())!=set(range(12)):
        raise ValueError('EMD-4608 released pose label encoding is invalid')
    label_map=ExtraTreesClassifier(n_estimators=500,n_jobs=1,random_state=0).fit(
        anchor_cs['alignments3D/pose'],anchor_labels)
    for dirname in expected:
        directory=root/dirname
        if dirname=='EMD-4608_J8':
            table=directory/'restacked_particles.cs'
            pose_table=directory/'J8_passthrough_particles.cs'
            cs=np.load(table,allow_pickle=False);pose_cs=np.load(pose_table,allow_pickle=False)
            raw_labels=np.asarray(json.loads((directory/'labels_for_clustering.json').read_text()))
            if len(raw_labels)!=len(cs) or not np.array_equal(cs['uid'],pose_cs['uid']):
                raise ValueError('EMD-4608 pose labels, restack rows, and CryoSPARC UIDs do not align')
            if raw_labels.dtype.kind not in 'iu' or set(np.unique(raw_labels).tolist())!=set(range(12)):
                raise ValueError('EMD-4608 released pose label encoding is invalid')
            pose=pose_cs['alignments3D/pose']
            label_map=ExtraTreesClassifier(n_estimators=500,n_jobs=1,random_state=0).fit(pose,raw_labels)
            labels=raw_labels
            field='labels_for_clustering.json (UID-aligned)'
            label_origin='author-released labels_for_clustering.json; retained directly'
        else:
            table=directory/'downsampled_particles.cs';cs=np.load(table,allow_pickle=False)
            if label_map is None:raise RuntimeError('EMD-4608 author label mapping must be loaded first')
            probabilities=label_map.predict_proba(cs['alignments3D/pose'])
            predicted=label_map.classes_[probabilities.argmax(axis=1)]
            labels,moves=balance_pose_labels(probabilities,predicted,per_class=2000)
            field='reconstructed_from_EMD-4608_author_labels_and_alignments3D_pose'
            label_origin='deterministic ExtraTrees pose-angle mapping fitted only to the released EMD-4608 labels, followed by the paper 2,000-per-class quota with minimum probability loss'
        if dirname=='EMD-4608_J8':moves=[]
        if len(cs)!=24000 or len(np.unique(cs['uid']))!=24000:raise ValueError(f'{dirname}: expected 24,000 unique author-selected particles')
        if labels.ndim!=1 or labels.dtype.kind not in 'iu' or set(np.unique(labels).tolist())!=set(range(12)):
            raise ValueError(f'{dirname}: unsupported author pose label encoding')
        counts=collections.Counter(labels.tolist())
        if sorted(counts.values())!=[2000]*12:raise ValueError(f'{dirname}: author pose class counts are not 12 x 2,000')
        stacks=[];by_name={}
        for blob in np.unique(cs['blob/path']):
            name=blob.decode() if isinstance(blob,bytes) else str(blob)
            stack=directory/('restack' if dirname=='EMD-4608_J8' else 'downsample')/Path(name).name
            if not stack.is_file():raise FileNotFoundError(stack)
            from dinov3.eval.eval_ood.datasets import _mrc_is_complete
            if not _mrc_is_complete(stack):raise ValueError(f'Truncated author pose image stack: {stack}')
            by_name[name]=stack
            stacks.append(dict(path=str(stack),size=stack.stat().st_size))
        label_by_uid={int(uid):int(label) for uid,label in zip(cs['uid'],labels)}
        for row in cs:
            name=row['blob/path'];name=name.decode() if isinstance(name,bytes) else str(name)
            label=label_by_uid[int(row['uid'])]
            records.append(dict(sample_id=f"{dirname}:{int(row['uid'])}",dataset=dirname.split('_')[0],
                pose_class=label,index=int(row['blob/idx']),path=str(by_name[name])))
        datasets.append(dict(dataset=dirname.split('_')[0],root=str(directory),particles=str(table),
            particles_sha256=sha(table),pose_metadata=str(directory/('J8_passthrough_particles.cs' if dirname=='EMD-4608_J8' else 'downsampled_particles.cs')),
            pose_metadata_sha256=sha(pose_table if dirname=='EMD-4608_J8' else table),
            label_source=str(directory/'labels_for_clustering.json') if dirname=='EMD-4608_J8' else None,
            label_source_sha256=sha(directory/'labels_for_clustering.json') if dirname=='EMD-4608_J8' else None,
            pose_label_field=field,pose_label_origin=label_origin,pose_class_encoding='0-based 12-class integer',
            n_particles=len(cs),n_pose_classes=12,particles_per_class=2000,
            predicted_class_counts=dict(sorted(collections.Counter(map(int,labels)).items())),
            quota_reassignments=moves,stacks=stacks))
    save(OUT/'cryo_pose.json',dict(protocol='cryo-ief-simulated-pose-knn-v1',
        source='https://zenodo.org/records/17066236',source_archive=str(archive),
        source_archive_md5=expected_md5,source_archive_sha256=sha(archive),paper='https://doi.org/10.1038/s41592-025-02916-8',
        label_reconstruction=dict(anchor_dataset='EMD-4608',anchor_file='labels_for_clustering.json',
            method="ExtraTreesClassifier(n_estimators=500, random_state=0) maps CryoSPARC alignments3D/pose to EMD-4608 published classes; enforce the paper's exact 2,000-per-class population by minimum-probability-loss assignment",
            caveat='Zenodo publishes categorical labels for EMD-4608 only; the angle-to-class mapping is reconstructed from those released labels and the paper description, not a separately published author script. Each transferred set may reassign at most 0.1% of particles to meet the published quota.'),
        datasets=datasets,records=records,n_datasets=12,n_particles=288000,
        metric='Per-dataset top-1 1-nearest-neighbor accuracy, macro-averaged over 12 datasets',
        k=1,feature_distance='cosine over L2-normalized frozen embeddings',
        distance_origin='shared FM/DINOv3 implementation; paper specifies k=1 but not cross-backbone distance',
        preprocessing='224 full particle field, per-image min/max normalization, deterministic; shared cross-backbone adaptation',
        clustering_note='Paper Fig.4 quantitatively reports k-NN pose-class accuracy and shows UMAP; CryoWizard K-means is a separate downstream module.'))


def read_pxct_table(path):
    """Read released MATLAB v7.3 MCOS table without requiring MATLAB."""
    import h5py
    with h5py.File(path) as f:
        refs = f['#subsystem#/MCOS'][()].ravel()
        for i, ref in enumerate(refs):
            obj = f[ref]
            if not isinstance(obj,h5py.Dataset) or obj.dtype != h5py.ref_dtype:
                continue
            columns = [f[x] for x in obj[()].ravel()]
            if not all(isinstance(x,h5py.Dataset) and x.attrs.get('MATLAB_class') == b'char' for x in columns):
                continue
            names = [''.join(map(chr,x[()].ravel())) for x in columns]
            if 'scores_XR' not in names:
                continue
            values = f[refs[i-5]][()].ravel()
            table = {}
            for name, value in zip(names, values):
                x = f[value]
                if name.endswith('cat'):
                    # Published table has categorical MCOS references, not numeric labels.
                    object_id = int(x[()].ravel()[4])
                    codes = f[refs[2*object_id-1]][()].T
                    categories = [''.join(map(chr,f[r][()].ravel()))
                                  for r in f[refs[2*object_id-2]][()].ravel()]
                    labels = [[categories[int(code)-1] for code in row] for row in codes]
                    table[name] = [[int(v) if v.isdigit() else v for v in row] for row in labels]
                elif x.dtype == h5py.ref_dtype:
                    table[name] = [''.join(map(chr,f[r][()].ravel())) for r in x[()].ravel()]
                else:
                    table[name] = x[()].T.tolist()
            return table
    raise ValueError(f'No author EMXR table found: {path}')


def pxct(download_cuboids=True):
    root = DATA/'xray_brain_ultrastructure'
    helper = root/'scripts/fetch_webknossos_tomograms.py'
    spec = importlib.util.spec_from_file_location('author_webknossos',helper)
    wk = importlib.util.module_from_spec(spec);spec.loader.exec_module(wk)
    records=[];datasets={};sources={}
    for specimen,filename,link,nvalid in [
        ('C319','synCaptcha_matTables.mat','https://wklink.org/1120',240),
        ('Y357','synCaptcha_matTables_Y357_3dot_B.mat','https://wklink.org/4296',29)]:
        source=root/'archives'/filename;sources[str(source)]=sha(source);table=read_pxct_table(source)
        keep=[i for i,x in enumerate(table['EMXRscored']) if x[0]]
        if len(keep)!=nvalid:raise ValueError('PXCT fully scored author population differs')
        metadata_path=OUT/'sources'/f'pxct_{specimen}_dataset.json'
        if metadata_path.exists():
            saved=json.loads(metadata_path.read_text());dataset=saved['dataset'];token=saved['token']
        else:
            _,token,dataset_id=wk.resolve_wklink(link);dataset=wk.fetch_dataset(dataset_id,token)
            save(metadata_path,dict(dataset=dataset,token=token,source=link))
        layers=dataset['dataSource']['dataLayers']
        layer=next(x for x in layers if x.get('category')=='color')
        if (1,1,1) not in [tuple(x['mag']) for x in layer['mags']]:raise ValueError('Native mag1 unavailable')
        scale=dataset['dataSource']['scale'];scale=scale['factor'] if isinstance(scale,dict) else scale
        # Coordinates are the publisher XR_xyz in the matched, z-reversed PXCT grid.
        shape=np.maximum(1,np.rint(1000/np.asarray(scale)).astype(int))
        dtype=np.dtype(layer['elementClass']);bb=layer['boundingBox'];lower=np.array(bb['topLeft']);upper=lower+np.array([bb[k] for k in ['width','height','depth']])
        datasets[specimen]=dict(source=link,metadata_sha256=sha(metadata_path),voxel_nm=scale,
            layer=layer['name'],shape_xyz=shape.tolist(),native_mag=[1,1,1])
        for i in keep:
            sid=specimen+':'+table['nodeID'][i];center=np.array(table['XR_xyz'][i],int);start=center-shape//2
            if np.any(start<lower) or np.any(start+shape>upper):raise ValueError(f'Author ROI out of bounds: {sid}')
            path=OUT/'pxct_native_rois'/f'{specimen}_{table["nodeID"][i]}.npy'
            if download_cuboids and not path.exists():
                query=urllib.parse.urlencode(dict(mag='1-1-1',token=token,x=int(start[0]),y=int(start[1]),z=int(start[2]),width=int(shape[0]),height=int(shape[1]),depth=int(shape[2])))
                url=f"{dataset['dataStore']['url']}/data/datasets/{dataset['id']}/layers/{layer['name']}/data?{query}"
                raw=download(url,path.with_suffix('.raw'))
                values=np.fromfile(raw,dtype=dtype)
                if values.size!=np.prod(shape):raise ValueError(f'Incomplete native cuboid: {sid}')
                path.parent.mkdir(parents=True,exist_ok=True)
                np.save(path,values.reshape(tuple(shape),order='F'))
                raw.unlink()
            records.append(dict(sample_id=sid,group_id=specimen,path=str(path),center_xyz=center.tolist(),
                shape_xyz=shape.tolist(),voxel_nm=scale,physical_roi_nm=1000,
                em_scores=table['scores_EM'][i],xr_scores=table['scores_XR'][i],
                em_mean=float(table['avgEM'][i][0]),xr_mean=float(table['avgXR'][i][0]),
                em_category=int(table['EM4cat'][i][0]),xr_category=int(table['XR4cat'][i][0]),
                input_sha256=sha(path) if path.exists() else None))
    if not download_cuboids:return records
    save(OUT/'pxct_synapse.json',dict(protocol='pxct-author-roi-confidence-v2',records=records,
        source='https://github.com/cboschp/ptychoStainedTissue',source_hashes=sources,datasets=datasets,
        official_task='Expert synapse presence assessment in1um3 regions, four ordered confidence categories',
        official_split=None,split='leave-one-specimen-out: C319 and Y357; project-defined FM adaptation',
        head='Train-only StandardScaler and fixed Ridge(alpha=1); predict mean FIBSEM confidence',
        primary_metric='four_category_accuracy',additional_metrics=['two_category_accuracy','confidence_mae'],
        preprocessing='All slices along each of three axes of the original mag1 cuboid; volume-wide min/max, grayscale repeated RGB, frozen features averaged across all slices; same for every FM',
        author_reference='Recompute human PXCT-vs-FIBSEM confusion with all valid official ROI annotations'))


def main():
    def film():
        from dinov3.eval.eval_ood.film_native import describe
        save(OUT/'film_spend.json',describe())
    p=argparse.ArgumentParser();p.add_argument('--task',choices=['bone','pneumonia','cryo','cryo_pose','pxct','film','all'],default='all');a=p.parse_args()
    for name,fn in [('bone',bone_age),('pneumonia',pneumonia),('cryo',cryo),('cryo_pose',cryo_pose),('pxct',pxct),('film',film)]:
        if a.task==name or (a.task=='all' and name!='cryo_pose'):
            fn();print('PREPARED',name,flush=True)

if __name__=='__main__':main()
