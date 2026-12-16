"""Recover the exact boundaries in a concatenated --quality rows stream for upstream paired scoring."""
import argparse,hashlib,numpy as np,sys,json
from safetensors.numpy import load_file
from pathlib import Path
def split(ref,target,source):
    t=load_file(ref)
    eligible=np.flatnonzero(np.diff(t['row_off'])>0)
    spans=[]
    for aa,bb in zip(t['conv_off'],t['conv_off'][1:]):
        a=int(aa);b=int(bb)
        row=eligible[(eligible>=a)&(eligible<b-1)]
        assert len(row) and np.all(t['roles'][row+1]==1)
        spans.append((int(row[0])-a,b-a-1))
    assert len(spans)==417 and len(eligible)==205459
    target.mkdir(exist_ok=False)
    h=hashlib.sha256()
    n=0
    for idx,(start,stop) in enumerate(spans):
        with (target/f'conv_{idx:04}.txt').open('xb') as f:
            for pos in range(start,stop):
                while True:
                    line=source.readline()
                    assert line,(idx,pos)
                    h.update(line)
                    if line.strip() and not line.startswith(b'#'):break
                v=line.split(None,2)
                assert len(v)==3 and int(v[0])==pos,(idx,pos,v[:2])
                assert int(v[1])==t['tokens'][int(t['conv_off'][idx])+pos+1]
                f.write(line);n+=1
    for line in source:
        assert not line.strip() or line.startswith(b'#')
        h.update(line)
    print(json.dumps(dict(conversations=len(spans),lines=n,scored=len(eligible),sha256=h.hexdigest())))
if __name__=='__main__':split(Path(sys.argv[1]),Path(sys.argv[2]),sys.stdin.buffer)
