import json,sys,csv,statistics,math,re
from pathlib import Path
def pct(x,y):return 100*(y/x-1)
def tabulate(root):
 out=[]
 for folder in root.iterdir():
  if not folder.is_dir():continue
  runs=[folder/str(i+'-'+tag) for i,tag in zip('1234',['control','pairs','pairs','control'])]
  if not all((r/'out.txt').is_file() for r in runs):continue
  ds=[json.loads((r/'out.txt').read_text()) for r in runs]
  if folder.name in ('prefillq5','prefillopen'):
   assert all(d['repetitions']==3 for d in ds)
   continue
  ii=[d['engine_info'] for d in ds]
  fields=['expert_slots_primary','expert_slots','ram_experts_mib','spill_experts','context','kv','batch_slots']
  tier=[tuple(x.get(k) for k in fields) for x in ii]
  print(folder.name,'stable tiers' if len(set(tier))==1 else 'PLACEMENT DRIFT',sorted(set(tier)))
  assert all(int(x['spill_experts'])==0 for x in ii)
  assert all(len(d['results'])==len(ds[0]['results']) and all(z['power_limit_w']==250 for z in d['gpus']) for d in ds)
  for group in zip(*(d['results'] for d in ds)):
   typ=group[0]['test']
   assert all(t['test']==typ and t['repetition']==1 for t in group)
   isread='prompt_tokens' in group[0]
   if isread:
    assert len(set(t['prompt_tokens'] for t in group))==1 and all(t['reused_tokens']==0 for t in group)
    typ='prefill '+str(group[0]['prompt_tokens'])
   fields=['engine_tok_s','wall_s'] if isread else ['tok_s','ms_per_window','passes_per_s','tokens','tokens_per_pass','acceptance_pct','decode_ms']
   for field in fields:
    a,b,c,d=vals=[t[field] for t in group]
    A=(a+d)/2;B=(b+c)/2
    if not min(vals):continue
    delta=pct(A,B)
    out.append([folder.name,typ,field,*vals,A,B,delta,pct(a,b),pct(d,c),len(set(tier))==1])
    if field in ['tok_s','engine_tok_s','passes_per_s']:print(f'{typ} {field} {A:.2f} -> {B:.2f} ({delta:+.2f}%)  {pct(a,b):+.1f}/{pct(d,c):+.1f}')
 with (root/'timing.csv').open('w') as f:
  w=csv.writer(f)
  w.writerow('suite fixture field A1 B1 B2 A2 A_mean B_mean change_pct pair1_pct pair2_pct placement_stable'.split());w.writerows(out)
if __name__=='__main__':tabulate(Path(sys.argv[1]))
