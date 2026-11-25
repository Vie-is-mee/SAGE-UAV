"""Run SAGE-③ mining on TRAIN-MONITOR held-out predictions, NOT val/test."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.hard_mining import select_hard_examples
p=argparse.ArgumentParser()
p.add_argument('--coco',required=True,help='COCO TRAIN-MONITOR annotations (subset of TRAIN)')
p.add_argument('--predictions',required=True,help='COCO detection predictions for TRAIN-MONITOR')
p.add_argument('--monitor-ids',required=True,help='text file with one TRAIN-MONITOR COCO image id per line')
p.add_argument('--source-split',required=True,choices=['train-monitor'])
p.add_argument('--out',default='results/hard_mining')
p.add_argument('--budget',type=int,default=100)
p.add_argument('--seed',type=int,default=2026)
p.add_argument('--checkpoint-id',default='',help='Identifier/hash of checkpoint evaluated on monitor')
p.add_argument('--synthetic-predictions',action='store_true',help='Only for CPU test fixture')
a=p.parse_args()
if not a.checkpoint_id and not a.synthetic_predictions:
 raise ValueError('Real mining requires --checkpoint-id for traceability')
if any(x in str(Path(a.coco)).lower() for x in ('validation','_val','_test','test-dev')):
 raise ValueError('Validation/test annotations prohibited for hard-example selection')
gt=json.loads(Path(a.coco).read_text(encoding='utf-8'))
pr=json.loads(Path(a.predictions).read_text(encoding='utf-8'))
ids=[int(s.strip()) for s in Path(a.monitor_ids).read_text().splitlines() if s.strip()]
res={m:select_hard_examples(gt,pr,ids,budget=a.budget,method=m,seed=a.seed)
     for m in ('random','hard_only','balanced')}
out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
(out/'selection.json').write_text(json.dumps(res,indent=2,ensure_ascii=False),encoding='utf-8')
requests=[]
for i in res['balanced']['selected_image_ids']:
 record=res['balanced']['audits'][str(i)]
 requests.append({'source_image_id':i,'source_split':'train-monitor',
                  'error_counts':record['errors'],'priority_score':record['score'],
                  'target_classes':[int(k) for k in record['per_class']],
                  'reason':'balanced_error_and_exploration',
                  'checkpoint_id':a.checkpoint_id or 'SYNTHETIC_DO_NOT_REPORT',
                  'synthetic':bool(a.synthetic_predictions)})
(out/'hard_requests.json').write_text(json.dumps(requests,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps({m:{k:res[m][k] for k in ('method','budget','selected_score_sum','selected_error_classes')}
                  for m in res},indent=2,ensure_ascii=False))
