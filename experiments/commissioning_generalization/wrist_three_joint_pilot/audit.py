"""Post-hoc fixed-pair and full-scan references, not information given to selectors."""
import argparse
import json
from pathlib import Path
import math

def main():
 p=argparse.ArgumentParser();p.add_argument('--run-root',type=Path,required=True);a=p.parse_args()
 rows=[json.loads(s) for s in (a.run_root/'cases.jsonl').read_text().splitlines()]
 protocol=json.loads((a.run_root/'protocol.json').read_text());count=len(protocol['actions'])
 counts=[[0]*count for _ in range(count)];full=0
 for row in rows:
  if row['failed']:continue
  masks=[[sum(1<<j for j,v in enumerate(r['rms_rad']) if v>math.radians(1.25)) for r in pair] for pair in row['rechecks']]
  for i in range(count):
   for j in range(count):counts[i][j]+=bool(masks[i][0]&masks[j][1])
  full+=any(row['success'][:3])
 best=max((counts[i][j],i,j) for i in range(count) for j in range(count))
 report={'best_fixed_two_distinct_or_same_profiles':{'successes':best[0],'profiles':[protocol['actions'][i]['name'] for i in best[1:]],'cap_s':13.5},
         'fixed_scan_all_three_twice_without_probe':{'successes':full,'reserved_cap_s':29.,'feasible_at_13_5_s':False,'scope':'banked reference; fixed six-run schedule, all costs charged'},
         'note':'Best fixed pair chosen on evaluation split as a strong post-hoc comparator; not a deployable fitted choice.'}
 (a.run_root/'fixed-audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
