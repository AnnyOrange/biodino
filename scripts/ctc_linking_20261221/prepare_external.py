"""Held-out external domains, 02 only. The pilot 01 lock stays fixed."""
import csv,json,sys,traceback
from prepare import ROOT,MANIFEST,PILOT,prepare

inventory='outputs/00_reports/biopano_ctc_scope_20261221/mask_inventory.csv'
with open(inventory) as f:
    domains=[r['dataset'] for r in csv.DictReader(f) if r['candidate']=='1' and r['dataset'] not in PILOT]
sources={r['domain']:r for r in map(json.loads,MANIFEST.open()) if r['role']=='test'}
domains.sort(key=lambda d:sources[d]['archive_bytes'])
if __name__=='__main__':
    for d in sys.argv[1:] or domains:
        try:
            prepare(d,sources[d]['archive'],'02')
        except Exception:
            print('failed in',d,flush=True)
            traceback.print_exc()
