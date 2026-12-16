"""Recompute upstream KLD and top-1, adding the paired PPL ratio and intervals without tokens or model access."""
from pathlib import Path
import numpy as np,json,sys
stem=sys.argv[1]
v=np.genfromtxt(stem+'-conversations.csv',delimiter=',',names=True)
assert len(v)==417 and v['rows'].sum()==205459 and (v['rows']>=v['ppl_rows']).all()
d=json.loads(Path(stem+'-paired.json').read_text())
rng=np.random.default_rng(0)
idx=rng.integers(0,len(v),size=(2000,len(v)))
def rates(name,side):
    num=v[side+'_'+{'KLD':'kld','top1':'same','ppl_ratio':'dlog'}[name]]
    den=v['ppl_rows' if name=='ppl_ratio' else 'rows']
    f=np.exp if name=='ppl_ratio' else lambda x:x
    return f(num.sum()/den.sum()), f(num[idx].sum(1)/den[idx].sum(1))
rows=[]
for name in ('KLD','top1','ppl_ratio'):
    a,ra=rates(name,'a');b,rb=rates(name,'b')
    diff=b-a
    se=(rb-ra).std(ddof=1)
    assert np.isclose(a,d['baseline']['stats'][name][0],atol=1e-10)
    assert np.isclose(b,d['candidate']['stats'][name][0],atol=1e-10)
    if name in d['paired']:
        assert np.isclose(d['paired'][name]['diff_paired_se'],se,atol=1e-10)
        assert np.isclose(d['paired'][name]['diff'],-diff,atol=1e-10)
    ci=np.percentile(rb-ra,[2.5,97.5])
    rows.append(dict(metric=name,A=a,A_se=ra.std(ddof=1),B=b,B_se=rb.std(ddof=1),B_minus_A=diff,paired_se=se,
                     p025=ci[0],p975=ci[1]))
    print(name,' '.join(f'{z:+.9f}' for z in [a,b,diff,se,*ci]))
Path(stem+'-bootstrap.json').write_text(json.dumps(rows,indent=2)+'\n')
