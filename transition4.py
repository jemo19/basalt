"""Exercise an elastic KV loan and return in one private engine process."""
from pathlib import Path
import subprocess as sp,sys,time,json,os,hashlib
pack=Path(sys.argv[1])
engine=Path(sys.argv[2])
length=int(sys.argv[3])
cache=sys.argv[4]
assert 300000<=length<=520000 and cache in ('2112','2240','2400','2800')
base,body,end=[list(map(int,s.split(','))) for s in Path('control/data/bench/prefill.ids').read_text().strip().splitlines()]
args=[str(engine),'--serve','--model',str(pack),'--spec','7','--kv','int8','--ple-io','direct','--expert-cache',cache,'--vram-reserve-mib','384','--max-context','524288','--drafter','dflash2','--grammar','on','--adapt-swaps','0','--peer-adapt-swaps','0','--gpu','1,0','--gpu-mode','peer','--prompt-cache','0']
mode=sys.argv[5]
assert mode in ('match','matchfixed','matchpeer','matchextra')
if mode=='matchfixed':args.append('--reproducible')
reserves={'match':('384','410'),'matchfixed':('384','416'),'matchpeer':('358','384'),'matchextra':('384','411')}
args[args.index('--vram-reserve-mib')+1]=reserves[mode][int(engine.parent.parent.name not in ('control','upstream'))]
print(json.dumps({'mode':mode, 'args':args}),flush=True)
p=sp.Popen(args,stdin=sp.PIPE,stdout=sp.PIPE,text=True,bufsize=1)
def receive(tag):
 tokens=[]
 for line in p.stdout:
  if line.startswith('ERR'): raise RuntimeError(line[:180])
  if line.startswith('T '):tokens.append(line.split()[1])
  if line.startswith(tag):return tokens,line.strip()
 raise RuntimeError('no '+tag)
def send(line):
 p.stdin.write(line+'\n');p.stdin.flush()
try:
 receive('READY')
 print('engine ready',flush=True)
 for n in [512,length,512,512,512]:
  repeat=n-len(base)-len(end)
  data=base+(body*((repeat+len(body)-1)//len(body)))[:repeat]+end
  assert len(data)==n
  ts=time.monotonic()
  send('GEN 48 '+','.join(map(str,data)))
  ids,line=receive('DONE')
  print(json.dumps({'prompt':n,'n':len(ids),'digest':hashlib.sha256(','.join(ids).encode()).hexdigest(),'s':time.monotonic()-ts}),flush=True)
  assert len(ids)>=2
finally:
 if p.poll() is None:
  send('QUIT')
  p.wait(timeout=45)
assert p.returncode==0
