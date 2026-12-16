"""Exploratory paired intervals. A process, rather than each repeated prompt, is the unit."""
from pathlib import Path
import csv,statistics as st,math
def results():
 data=list(csv.DictReader(open('prefill.csv')))
 body='### Unbound order check\n\n'
 body+='The separate prefill-only check used both ABBA and BAAB with three measurements per prompt length per start. The first 132K measurement changed direction between orders. The averages over all three were lower for the candidate in both orders. Four adjacent process pairs give limited precision. The intervals below are exploratory two-sided 95% paired Student t intervals across process means (three degrees of freedom). They include zero. They do not establish equivalence. Wall time includes the remainder of the native request and can move differently from the reported engine rate.\n\n'
 body+='| Input | Measure | Base | Test | Test − base | Paired interval |\n|---:|---|---:|---:|---:|---:|\n'
 for n in ['16676','132466']:
  for field,unit in [('tok_s','Engine tok/s'),('wall_seconds','Wall ms')]:
   base=[];test=[]
   for block in ['prefillq5','reverseq5']:
    v=[]
    for i in range(1,5):
     rows=[r for r in data if r['input']==n and r['suite']==block and r['run'].startswith(str(i))]
     assert len(rows)==3
     v.append((rows[0]['run'].split('-')[1],st.mean(float(x[field])*(1000 if field=='wall_seconds' else 1) for x in rows)))
    for k in (0,2):
     pair=dict(v[k:k+2]);base.append(pair['control']);test.append(pair['pairs'])
   change=[b-a for a,b in zip(base,test)]
   d=st.mean(change);ci=3.182446305284263*st.stdev(change)/math.sqrt(len(change))
   body+=f'| {int(n):,} | {unit} | {st.mean(base):,.2f} | {st.mean(test):,.2f} | {d:+.2f} | [{d-ci:+.2f}, {d+ci:+.2f}] |\n'
 return body+'\n'
if __name__=='__main__':print(results())
