"""Inference worker. Only needs public/, Python 3.10+ and a fresh output directory."""
import argparse
import base64
import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
import urllib.request
from pathlib import Path

MODEL = 'gpt-5.4-2026-03-05'
TASK = {
    'blood': 'Identify the blood cell type in the query crop.',
    'qpi': 'Identify the cultured cell line in the quantitative phase microscopy query image.',
    'bbbc005': 'Estimate the total number of cells visible in the synthetic microscopy image.',
}
INSTRUCTIONS = (
    'Classify one anonymous image for a research benchmark. Use only visible image evidence '
    'and the supplied class definitions and examples, if any. Do not infer labels from ordering. '
    'Each reference sheet contains a grid of same-class training examples in row-major order. '
    'Ignore unused black tiles at the end. The final image is one independent query. '
    'Choose exactly one listed label for that image even when uncertain. '
    'For a count task, return the best non-negative integer estimate.'
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def content(text):
    return {'type': 'input_text', 'text': text}


def image(directory, plan, name):
    if not re.fullmatch('[a-f0-9]{24}[.]png', name):
        raise ValueError('Bad anonymous name')
    raw = (directory / name).read_bytes()
    if sha(raw) != plan['hashes'][name]:
        raise ValueError('Image changed')
    data = base64.b64encode(raw).decode('ascii')
    return {'type': 'input_image', 'image_url': 'data:image/png;base64,'+data, 'detail': 'high'}


def prefix(directory, plan, arm):
    parts = [content(TASK[plan['task']] + ' Allowed labels: ' + ', '.join(plan['labels']) + '.')]
    for label, count, name in plan['arms'][arm]:
        if label not in plan['labels'] or name in plan['queries']:
            raise ValueError('Invalid support')
        parts.extend([content(f'Reference label: {label}. Valid tiles: {count}.'),
                      image(directory, plan, name)])
    return parts


def request(model, labels, examples, query, output_key='label'):
    if output_key == 'count':
        field = {'type': 'integer', 'minimum': 0}
    else:
        field = {'type': 'string', 'enum': labels}
    schema = {'type': 'object', 'properties': {output_key: field},
              'required': [output_key], 'additionalProperties': False}
    parts = examples + [content('Query. Predict its label.'), query]
    return dict(model=model, instructions=INSTRUCTIONS, store=False, tools=[], tool_choice='none',
                input=[{'role': 'user', 'content': parts}],
                text={'format': dict(type='json_schema', name='prediction', strict=True, schema=schema)})


def send(body):
    req = urllib.request.Request('https://api.openai.com/v1/responses', data=body,
                                 headers={'Authorization': 'Bearer '+os.environ['OPENAI_API_KEY'],
                                          'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)


def parse(result, labels, output_key='label'):
    parts = [c for item in result.get('output', []) if item['type'] == 'message'
             for c in item['content']]
    if result.get('status') != 'completed' or len(parts) != 1 or parts[0]['type'] != 'output_text':
        raise ValueError('No completed structured prediction. Run paused.')
    obj = json.loads(parts[0]['text'])
    if list(obj) != [output_key]:
        raise ValueError('Invalid answer')
    if output_key == 'count':
        if not isinstance(obj[output_key], int) or obj[output_key] < 0:
            raise ValueError('Invalid count')
    elif obj[output_key] not in labels:
        raise ValueError('Invalid answer')
    return obj[output_key]


def run(directory, dest, model=MODEL, limit=1, live=False, configured=False, selected_arms=None,
        concurrency=1):
    raw = (directory / 'plan.json').read_bytes()
    plan = json.loads(raw)
    output_key = plan.get('output_key', 'label')
    spec = dict(plan_sha256=sha(raw), worker_sha256=sha(Path(__file__).read_bytes()), model=model)
    if live:
        if configured:
            from config_api import provider, send_configured
            endpoint, _ = provider()
            spec.update(endpoint=endpoint, transport_sha256=sha(Path(__file__).with_name('config_api.py').read_bytes()))
        elif not os.getenv('OPENAI_API_KEY'):
            raise SystemExit('Set OPENAI_API_KEY in the worker environment')
        dest.mkdir(parents=True, exist_ok=True)
        lock = dest/'spec.json'
        if lock.exists():
            if json.loads(lock.read_text()) != spec:
                raise ValueError('Model, worker or blind set changed. Use a new run directory.')
        else:
            with lock.open('x') as f:
                json.dump(spec, f)
    arms = [arm for arm in plan['arms'] if selected_arms is None or arm in selected_arms]
    jobs = []
    for arm in arms:
        examples = prefix(directory, plan, arm)
        for name in plan['queries']:
            path = dest / (arm+'_'+name+'.json')
            if not live or not path.exists():
                jobs.append((arm, name, examples))
    if not live:
        for arm, name, examples in jobs[:len(arms)]:
            payload = request(model, plan['labels'], examples, image(directory, plan, name), output_key)
            print(arm, 'requests:', len(plan['queries']), 'images/request:', len(examples)//2+1,
                  'first request MiB:', round(len(json.dumps(payload))/2**20, 3))
        return
    jobs = jobs[:limit]

    def process(job):
        arm, name, examples = job
        path = dest / (arm+'_'+name+'.json')
        query = image(directory, plan, name)
        payload = request(model, plan['labels'], examples, query, output_key)
        if configured:
            payload['stream'] = True
        body = json.dumps(payload, separators=(',', ':')).encode()
        # A pending marker makes uncertain network outcomes visible and prevents
        # an automatic retry from silently duplicating a billed request.
        marker = path.with_suffix('.pending')
        marker.write_text(sha(body))
        result = send_configured(body, endpoint) if configured else send(body)
        if configured and result.get('model') != model:
            raise ValueError('Returned model differs from requested model: '+str(result.get('model'))[:60])
        value = parse(result, plan['labels'], output_key)
        record = dict(arm=arm, query=name, label=value, response_id=result['id'],
                      model=result['model'], usage=result.get('usage'), request_sha256=sha(body))
        marker.write_text(json.dumps(record))
        marker.replace(path)
        return arm, result.get('usage', {}).get('total_tokens'), path.name

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futures = [pool.submit(process, job) for job in jobs]
        for future in as_completed(futures):
            arm, tokens, name = future.result()
            print('Saved', arm, name, 'tokens:', tokens, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('public', type=Path)
    p.add_argument('predictions', type=Path)
    p.add_argument('--model', default=MODEL)
    p.add_argument('--config-provider', action='store_true', help='Use active config.toml Responses provider (Python 3.11+)')
    p.add_argument('--send', action='store_true', help='Upload images and incur API charges')
    p.add_argument('--max-calls', type=int, default=1, help='Max NEW requests this invocation')
    p.add_argument('--arms', nargs='+', default=None, help='Only run named arms, for example zero')
    p.add_argument('--concurrency', type=int, default=1)
    a = p.parse_args()
    if a.max_calls < 1:
        p.error('max-calls must be positive')
    run(a.public, a.predictions, a.model, a.max_calls, a.send, a.config_provider, a.arms,
        a.concurrency)
