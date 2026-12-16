import csv,statistics as st,json
from pathlib import Path
def analyze():
 rows=[]
 table='## Repeated prefill checks on D and E\n\n'
 table+='These are additional prefill-only runs on the final two builds. Each of four fresh processes per block read both input lengths three times with a new prefix for each request, with zero prompt reuse. The first row of each pair uses just the first read of that size per process. The other uses that process’s mean over all three. The first two blocks use baseline, candidate, candidate, baseline. The last block reverses that order. Keep the four processes as the unit of comparison. The repeats within a single process are correlated.\n\n'
 table+='| Pack | Input | Reads | Run 1 | Run 2 | Run 3 | Run 4 | Base mean | Test mean | Δ |\n|---|---:|---|---:|---:|---:|---:|---:|---:|---:|\n'
 for tag,pack in [('prefillq5','Unbound'),('prefillopen','OpenUncensored'),('reverseq5','Unbound BAAB')]:
  ds=[]
  rev=tag=='reverseq5'
  for arm in (('1-pairs','2-control','3-control','4-pairs') if rev else ('1-control','2-pairs','3-pairs','4-control')):
   p=Path('evidence',tag,arm)
   d=json.loads((p/'out.txt').read_text())
   vals=d['results']
   assert int(d['repetitions'])==3 and sorted((r['repetition'],r['prompt_tokens']) for r in vals)==[(i,t) for i in [1,2,3] for t in [16676,132466]]
   assert len(d['gpus'])==2 and all(int(g['power_limit_w'])==250 for g in d['gpus'])
   assert '10240 of 10240 on the GPUs' in (p/'logs/engine.log').read_text()
   assert int(d['engine_info']['spill_experts'])==0
   for v in vals:
    assert v['reused_tokens']==0
    rows.append([tag,arm,v['repetition'],v['prompt_tokens'],v['reused_tokens'],v['engine_tok_s'],v['wall_s']])
   ds.append(d)
  assert len({x['engine_info']['expert_slots_primary'] for x in ds})==1
  for length in (16676,132466):
   for cnt in (1,3):
    v=[st.mean(r['engine_tok_s'] for r in d['results'] if r['prompt_tokens']==length and r['repetition']<=cnt) for d in ds]
    a,b=st.mean(v[::3]),st.mean(v[1:3])
    if rev:a,b=b,a
    table+='| '+' | '.join([pack,f'{length:,}','First' if cnt==1 else 'All 3',*[f'{x:,.2f}' for x in v+[a,b]],f'{100*(b/a-1):+.2f}%'])+' |\n'
 with Path('prefill.csv').open('w') as f:
  w=csv.writer(f)
  w.writerow(['suite','run','repetition','input','reuse','tok_s','wall_seconds'])
  w.writerows(rows)
 assert len(rows)==72
 return table+'\n'
if __name__=='__main__':print(analyze())
