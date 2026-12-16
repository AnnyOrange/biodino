"""Apply user-approved reporting domains; never modify scores or completion flags."""
import csv,io,json,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'outputs/00_reports/hs0_hs6_1tb_5tb_fm14_20260924'
MOVED={'bccd','nucls_qc','spheroid_lsfm'}
def atomic(p,s):
 t=p.with_name(p.name+f'.{os.getpid()}.tmp');t.write_text(s);t.replace(p)
def apply_csv(p):
 if not p.exists():return
 reader=csv.DictReader(io.StringIO(p.read_text()));fields=reader.fieldnames;rows=list(reader)
 if not fields or 'domain' not in fields:return
 changed=False
 for r in rows:
  if r.get('dataset') in MOVED and r['domain']!='ID':r['domain']='ID';changed=True
 if changed:
  out=io.StringIO();w=csv.DictWriter(out,fieldnames=fields);w.writeheader();w.writerows(rows);atomic(p,out.getvalue())
def main():
 for p in [ROOT/'plot/paper_figure_config.json',ROOT/'outputs/02_eval_runs/unified_paper/config.json']:
  x=json.loads(p.read_text())
  for t in x['tasks']:
   if t['dataset'] in MOVED:t['domain']='ID'
  atomic(p,json.dumps(x,indent=2,ensure_ascii=False)+'\n')
 for name in ['paper_results.csv','fm_canonical_paper_results.csv','fm_paper_results_long.csv']:
  apply_csv(REPORT/name)
 apply_csv(Path('/mnt/liyixin22/fm/reports/fm_canonical_paper_results.csv'))
 print('Reporting domains updated; values, seeds, splits, status preserved')
if __name__=='__main__':main()
