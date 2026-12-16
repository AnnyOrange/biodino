#!/usr/bin/env python3
"""Download, verify, prepare, and queue the Cryo-IEF pose comparison."""
from __future__ import annotations
import concurrent.futures
import csv
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/02_eval_runs/unified_paper'
DATA=Path('/mnt/huawei_deepcad/benchmark/ood/cryo_em_foundation_model')
ARCHIVE=DATA/'archives/12_simulated_datasets_author_17066236_full_20261104.zip'
SEGMENT_STEM=DATA/'archives/12_simulated_datasets_author_17066236_full_20261104.zip.segment'
STATE=OUT/'author_task_v2/cryo_pose_campaign/status.json'
URL='https://zenodo.org/records/17066236/files/12_simulated_datasets.zip?download=1'
SIZE=42933350622
MD5='5f788e5d73dccf8d4b97efb5f4f3041f'
N_SEGMENTS=16
LOCK=threading.Lock()
DOWNLOAD_PROXY=os.environ.get('CRYO_DOWNLOAD_PROXY')
DOWNLOAD_OPENER=(urllib.request.build_opener(urllib.request.ProxyHandler(
    {'http':DOWNLOAD_PROXY,'https':DOWNLOAD_PROXY})) if DOWNLOAD_PROXY else None)


def open_download(request):
    return (DOWNLOAD_OPENER.open(request,timeout=180) if DOWNLOAD_OPENER
            else urllib.request.urlopen(request,timeout=180))


def downloaded_bytes():
    total=0
    for i in range(N_SEGMENTS):
        path=Path(str(SEGMENT_STEM)+f'{i:02d}')
        if path.exists():total+=min(path.stat().st_size,SIZE*(i+1)//N_SEGMENTS-SIZE*i//N_SEGMENTS)
    return total


def status(stage,**extra):
    STATE.parent.mkdir(parents=True,exist_ok=True)
    value=dict(stage=stage,updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**extra)
    temp=STATE.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(STATE)


def fetch_segment(index):
    start=SIZE*index//N_SEGMENTS
    end=SIZE*(index+1)//N_SEGMENTS-1
    target=Path(str(SEGMENT_STEM)+f'{index:02d}')
    target.parent.mkdir(parents=True,exist_ok=True)
    expected=end-start+1
    failures=0
    reported=target.stat().st_size
    while target.stat().st_size<expected:
        before=target.stat().st_size
        offset=start+before
        request=urllib.request.Request(URL,headers={'Range':f'bytes={offset}-{end}','User-Agent':'dinov3-ood-author-task/1.0'})
        try:
            with open_download(request) as response:
                content_range=response.headers.get('Content-Range','')
                match=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',content_range)
                if response.status!=206 or not match or tuple(map(int,match.groups()))!=(offset,end,SIZE):
                    raise RuntimeError(f'Unexpected range response: status={response.status}, Content-Range={content_range!r}')
                with target.open('ab') as stream:
                    while True:
                        try:block=response.read(4*1024*1024)
                        except http.client.IncompleteRead as error:
                            block=error.partial
                            if block:stream.write(block)
                            raise
                        if not block:break
                        stream.write(block)
                        if target.tell()-reported>=16*1024*1024:
                            reported=target.tell()
                            with LOCK:status('downloading',bytes_downloaded=downloaded_bytes(),total_bytes=SIZE,
                                segments_complete=sum(Path(str(SEGMENT_STEM)+f'{i:02d}').exists() and
                                    Path(str(SEGMENT_STEM)+f'{i:02d}').stat().st_size==SIZE*(i+1)//N_SEGMENTS-SIZE*i//N_SEGMENTS
                                    for i in range(N_SEGMENTS)))
        except Exception as error:
            failures=failures+1 if target.stat().st_size==before else 0
            if failures>20:raise RuntimeError(f'Segment {index} failed after retries') from error
            time.sleep(min(60,2**min(failures,6)))
        if target.stat().st_size>expected:
            raise RuntimeError(f'Segment {index} exceeds expected byte count')
        reported=target.stat().st_size
        with LOCK:status('downloading',bytes_downloaded=downloaded_bytes(),total_bytes=SIZE,
            segments_complete=sum(Path(str(SEGMENT_STEM)+f'{i:02d}').exists() and
                Path(str(SEGMENT_STEM)+f'{i:02d}').stat().st_size==SIZE*(i+1)//N_SEGMENTS-SIZE*i//N_SEGMENTS
                for i in range(N_SEGMENTS)))


def download_archive():
    if ARCHIVE.exists() and ARCHIVE.stat().st_size==SIZE:
        return
    status('downloading',bytes_downloaded=downloaded_bytes(),total_bytes=SIZE,segments_complete=0,
           proxy=(urllib.parse.urlsplit(DOWNLOAD_PROXY).netloc if DOWNLOAD_PROXY else 'environment/default'))
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(fetch_segment,range(N_SEGMENTS)))
    temp=ARCHIVE.with_suffix('.zip.assembling')
    with temp.open('wb') as output:
        for i in range(N_SEGMENTS):
            segment=Path(str(SEGMENT_STEM)+f'{i:02d}')
            with segment.open('rb') as source:
                while block:=source.read(16*1024*1024):output.write(block)
    digest=hashlib.md5()
    with temp.open('rb') as stream:
        for block in iter(lambda:stream.read(16*1024*1024),b''):digest.update(block)
    if temp.stat().st_size!=SIZE or digest.hexdigest()!=MD5:
        raise RuntimeError(f'Zenodo archive verification failed: size={temp.stat().st_size}, md5={digest.hexdigest()}')
    temp.replace(ARCHIVE)
    status('archive_verified',bytes=SIZE,md5=MD5)


def prepare_inputs():
    python='/mnt/huawei_deepcad/eval_envs/retest_20260918_v2/bin/python'
    subprocess.run([python,str(ROOT/'scripts/prepare_ood_author_v2.py'),'--task','cryo_pose'],cwd=ROOT,check=True)
    manifest=ROOT/'outputs/02_eval_inputs/ood_author_v2/cryo_pose.json'
    json.loads(manifest.read_text())
    status('inputs_prepared',manifest=str(manifest))


def create_queue():
    models=json.loads((OUT/'config.json').read_text())['models']
    queue=[]
    for model in models:
        name=model['model']
        result=OUT/'author_task_v2/results'/name/'cryo_pose'/'component_result.json'
        allowed_hosts=['deepcad'] if model.get('kind')=='fm' else [model['execution_host']] if model.get('execution_host') else ['5090-zxr']
        queue.append(dict(key=f'{name}__cryo_pose_author_v2',model=name,dataset='cryo_pose_author_v2',
            task='cryo_pose_clustering',entrypoint='run_ood_author_probe.py',
            args=['--model',name,'--task','cryo_pose_clustering'],min_free_mib=8192,
            expected_peak_mib=10240,host_peak_mib=32768,result=str(result),
            model_kind=model['kind'],queue_scope='ood_author_task_v2',allowed_hosts=allowed_hosts,
            log=str(OUT/'author_task_v2/logs'/f'{name}__cryo_pose.log')))
    path=OUT/'cryo_pose_author_v2_queue.json'
    payload=dict(protocol='cryo-ief-simulated-pose-knn-v1',stage='author_pose_reconstruction',models=[x['model'] for x in models],tasks=queue)
    if path.exists():
        existing=json.loads(path.read_text())
        if existing.get('stage')=='complete':existing['stage']=payload['stage']
        if existing!=payload:raise RuntimeError(f'Existing Cryo pose queue differs from the frozen model registry: {path}')
    else:
        temp=path.with_suffix('.tmp');temp.write_text(json.dumps(payload,indent=2)+'\n');temp.replace(path)
    status('queued',queue=str(path),models=len(models),completed=sum(Path(x['result']).exists() for x in queue))
    return path


def write_results(tasks):
    dataset_ids=['EMD-0097','EMD-10102','EMD-10847','EMD-16651','EMD-24057','EMD-24823',
        'EMD-26062','EMD-27990','EMD-29879','EMD-41856','EMD-4608','EMD-9648']
    model_kinds={x['model']:x['kind'] for x in json.loads((OUT/'config.json').read_text())['models']}
    rows=[]
    for task in tasks:
        result_path=Path(task['result'])
        if not result_path.exists():continue
        result=json.loads(result_path.read_text());metrics=result['metrics']
        if result.get('n_samples')!=288000 or metrics.get('n_datasets')!=12 or metrics.get('k')!=1:
            raise RuntimeError(f"Completed Cryo pose result has unexpected population/metric: {task['model']}")
        by_dataset=metrics['pose_top1_1nn_accuracy_by_dataset']
        if set(by_dataset)!=set(dataset_ids):raise RuntimeError(f"Cryo pose result dataset IDs differ: {task['model']}")
        rows.append(dict(model=task['model'],kind=model_kinds[task['model']],
            macro_top1_1nn=float(metrics['pose_top1_1nn_accuracy_macro']),
            **{dataset:float(by_dataset[dataset]) for dataset in dataset_ids},
            checkpoint=result['checkpoint'],manifest_sha256=result['manifest_sha256'],
            prediction_sha256=result['prediction_sha256']))
    base=OUT/'author_task_v2/cryo_pose_campaign';base.mkdir(parents=True,exist_ok=True)
    csv_path=base/'pose_comparison.csv'
    fields=['model','kind','macro_top1_1nn',*dataset_ids,'checkpoint','manifest_sha256','prediction_sha256']
    temp=csv_path.with_suffix('.csv.tmp')
    with temp.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    temp.replace(csv_path)
    json_path=base/'pose_comparison.json';temp=json_path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(dict(protocol='cryo-ief-simulated-pose-knn-v1',metric='per-dataset top-1 1-NN macro mean',
        completed_models=len(rows),total_models=len(tasks),rows=rows),indent=2)+'\n');temp.replace(json_path)


def start_workers(queue):
    python='/mnt/huawei_deepcad/eval_envs/retest_20260918_v2/bin/python'
    tasks=json.loads(queue.read_text())['tasks']
    while True:
        completed=sum(Path(task['result']).exists() for task in tasks)
        write_results(tasks)
        if completed==len(tasks):
            queue_state=json.loads(queue.read_text());queue_state['stage']='complete'
            temp=queue.with_suffix('.tmp');temp.write_text(json.dumps(queue_state,indent=2)+'\n');temp.replace(queue)
            status('complete',queue=str(queue),models=len(tasks),completed=completed,pending=0)
            return
        workers=[]
        for gpu in range(4):
            for slot in range(5):
                name=f'cryo_pose_author_v2_{gpu}_{slot}'
                ident=f'5090-zxr_gpu{gpu}_slot{name}'
                state=OUT/'states'/f'worker_{ident}.json'
                live=False
                try:
                    info=json.loads(state.read_text());pid=int(info['pid'])
                    args=Path(f'/proc/{pid}/cmdline').read_bytes()
                    live=b'unified_paper_queue.py' in args and name.encode() in args
                except (OSError,ValueError,KeyError,json.JSONDecodeError):pass
                if not live:
                    result=subprocess.run([python,str(ROOT/'scripts/launch_unified_priority_worker.py'),
                        '--host-label','5090-zxr','--gpu',str(gpu),'--queue',queue.name,'--slot',name],
                        cwd=ROOT,text=True,capture_output=True,check=True)
                    workers.append(json.loads(result.stdout))
        terminal=[]
        for task in tasks:
            attempt=OUT/'states'/f"{task['key']}_attempts.json"
            try:attempts=json.loads(attempt.read_text()).get('attempts',0)
            except (OSError,json.JSONDecodeError):attempts=0
            if attempts>=2 and not Path(task['result']).exists():terminal.append(task['model'])
        local=[task for task in tasks if not task.get('allowed_hosts') or '5090-zxr' in task['allowed_hosts']]
        local_completed=sum(Path(task['result']).exists() for task in local)
        stage='complete' if completed==len(tasks) else 'local_complete_remote_pending' if local_completed==len(local) else 'evaluating'
        status(stage,queue=str(queue),models=len(tasks),completed=completed,pending=len(tasks)-completed,
            local_models=len(local),local_completed=local_completed,host_restricted_pending=[
                task['model'] for task in tasks if task.get('allowed_hosts') and not Path(task['result']).exists()],
            terminal_failures=terminal,workers_started=workers)
        time.sleep(60)


def main():
    try:
        download_archive();prepare_inputs();queue=create_queue();start_workers(queue)
    except Exception as error:
        status('error',error=repr(error))
        raise


if __name__=='__main__':main()
