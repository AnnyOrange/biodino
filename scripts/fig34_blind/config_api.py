"""Read the selected provider in memory. Never redirect credentials to another host."""
import json
import os
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def provider():
    path = Path(os.getenv('CODEX_HOME', Path.home()/'.codex'))/'config.toml'
    with path.open('rb') as f:
        cfg = tomllib.load(f)
    entry = cfg['model_providers'][cfg['model_provider']]
    parsed = urllib.parse.urlsplit(entry['base_url'])
    if (parsed.scheme != 'https' or not parsed.hostname or parsed.username is not None
            or parsed.query or parsed.fragment or entry.get('wire_api') != 'responses'):
        raise ValueError('Expected HTTPS Responses provider')
    token = entry.get('experimental_bearer_token') or os.getenv(entry.get('env_key', ''))
    if not token:
        raise ValueError('No provider key available')
    headers = dict(entry.get('http_headers', {}))
    headers.update({'Authorization': 'Bearer '+token, 'Content-Type': 'application/json'})
    return entry['base_url'].rstrip('/')+'/responses', headers


def send_configured(body, endpoint):
    url, headers = provider()
    if url != endpoint:
        raise ValueError('Provider changed')
    req = urllib.request.Request(url, data=body, headers=headers)
    with urllib.request.build_opener(NoRedirect()).open(req, timeout=300) as r:
        if 'text/event-stream' in r.headers.get('Content-Type', ''):
            for line in r:
                if line.startswith(b'data:') and line[5:].strip() != b'[DONE]':
                    event = json.loads(line[5:])
                    if event.get('type') == 'response.completed':
                        return event['response']
            raise ValueError('Stream ended without a completed response')
        return json.load(r)
