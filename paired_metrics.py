"""Full assistant reference comparison using the upstream scorer and retained conversation aggregates."""
from pathlib import Path
import csv,numpy as np,json,hashlib,sys
if __name__=='__main__':
    tools,ref,dir_a,dir_b,stem=sys.argv[1:]
    sys.path.insert(0,tools)
    import score
    assert hashlib.sha256(Path(ref).read_bytes()).hexdigest()=='6ad492ae43420865c5fa0fb73b1fab16a71a2c285f7ed9028a2293cf3dee3957'
    B=2000
    def summaries(directory):
        files=sorted(str(p) for p in Path(directory).glob('conv_*.txt'))
        assert len(files)==417
        d=score.load_basalt(ref,files)
        mask=d['role']==1
        assert np.all(mask) and len(mask)==205459 and np.unique(d['conv']).size==417
        pr=score.per_row(d)
        out,info=score.summarize(d,pr,mask,B)
        by_conv={'n':np.bincount(d['conv']),'kld':np.bincount(d['conv'],weights=pr['kld']),
                 'same':np.bincount(d['conv'],weights=pr['same']),'present':np.bincount(d['conv'],weights=pr['has']),
                 'dlog':np.bincount(d['conv'],weights=pr['nllq']-pr['nllb'])}
        return d,pr,dict(stats={k:list(map(float,v)) for k,v in out.items()},info=info),by_conv
    a,ap,asummary,av=summaries(dir_a)
    b,bp,bsummary,bv=summaries(dir_b)
    assert np.array_equal(a['rows'],b['rows']) and np.array_equal(a['conv'],b['conv'])
    assert np.array_equal(av['present'],bv['present']) and np.array_equal(av['n'],bv['n'])
    paired=score.paired(a,ap,b,bp,a['role']==1,B)
    res=dict(baseline=asummary,candidate=bsummary,paired=paired,
             same_candidate_baseline_top1=int(np.count_nonzero(a['ttop1']==b['ttop1'])),
             rows=int(len(a['rows'])),boot=B)
    Path(stem+'-paired.json').write_text(json.dumps(res,indent=2)+'\n')
    with open(stem+'-conversations.csv','w') as f:
        w=csv.writer(f)
        w.writerow(['conversation','rows','ppl_rows','a_kld','a_same','a_dlog','b_kld','b_same','b_dlog'])
        for c in range(417):
            w.writerow([c,av['n'][c],av['present'][c],*[v[k][c] for v in (av,bv) for k in ('kld','same','dlog')]])
    print(json.dumps(paired,indent=2))
