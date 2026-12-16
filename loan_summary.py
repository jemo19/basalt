"""Include every generated token hash and logged GPU count in the KV transition checks."""
from pathlib import Path
import re,json,csv
def read(p):
 raw=(p/'out.txt').read_text()
 lines=list(map(json.loads,(s for s in raw.splitlines() if s.startswith('{'))))
 args=lines.pop(0)['args'] if 'args' in lines[0] else None
 reserve=int(args[args.index('--vram-reserve-mib')+1]) if args else 384
 assert [r['prompt'] for r in lines] in ([512,510000,512],[512,510000,512,512,512])
 log=(p/'err.txt').read_text()
 primary,start,end=map(int,re.search(r'with the main card.s (\d+) experts that is (\d+) of (\d+) on the GPUs',log).groups())
 peer,dups=map(int,re.search(r'peer GPU \d+: (\d+) experts, .*?, (\d+) of them copies',log).groups())
 assert primary+peer-dups==start==end==10240
 before,after=map(int,re.search(r'510\d+ cells backed \(\+\d+ MiB\), the expert cache (\d+) -> (\d+) slots',log).groups())
 assert before==primary
 held,taken,moved=map(int,re.search(r'peer held (\d+) and took (\d+) of the (\d+) experts',log).groups())
 assert held+taken==moved==before-after
 drop=log.count('a GPU copy is missing, plan on the host')
 back=log.count('both cards cover every expert, plan on the device')
 assert 'control' in p.name or drop>0
 ids=[v['digest'] for v in lines]
 assert all(re.fullmatch('[a-f0-9]{64}',v) for v in ids)
 fixed=bool(args and '--reproducible' in args)
 build=('D' if 'control' in p.name else 'E') if p.parent.name.startswith('head') else ('A' if 'control' in p.name else 'C')
 return dict(run=p.parent.name,build=build,fixed=fixed,reserve=reserve,primary=primary,peer=peer,duplicate=dups,remaining=after,moved=moved,held=held,taken=taken,drop=drop,back=back,ids=ids,output=[v['n'] for v in lines])
def report():
 txt='## Elastic KV and the following request\n\n'
 txt+='Each fresh engine starts with full expert coverage. It generates up to 48 tokens after 512 input tokens, then 510,000, then the original 512 again. Follow-ups repeat the short request three times in the same process. The prompt cache is disabled. Matching letters denote identical generated token sequences across all rows of the same column group. The longer request has its own letters. The evidence contains the full SHA-256 for each sequence.\n\n'
 txt+='| Test | Build | Reserve MiB | Primary → after loan | Peer / copies | First | Long | Returns |\n|---|---|---:|---:|---:|---|---|---|\n'
 keys={}; result=[]
 for tag,title in [('loans','Initial'),('loansfixed','Reproducible'),('loanscross','Reserve crossover'),('loansrepeat','Repeat'),('loansmatch','Match A'),('loansmatchedfixed','Match A reproducible'),('loanspeer','Match C'),('loansextra','Additional control'),('headloan','New upstream'),('headmatch','New upstream crossover')]:
  if not Path('evidence',tag).exists():continue
  for arm in ('1-control','2-pairs'):
   r=read(Path('evidence',tag,arm))
   result.append(r)
   assert r['fixed']==(tag in ('loansfixed','loansmatchedfixed'))
   letters=[keys.setdefault(d,chr(97+len(keys)))+' ('+str(n)+')' for d,n in zip(r['ids'],r['output'])]
   txt+='| '+' | '.join([title,r['build'],str(r['reserve']),f"{r['primary']:,} → {r['remaining']:,}",f"{r['peer']:,} / {r['duplicate']}",*letters[:2],', '.join(letters[2:])])+' |\n'
 Path('loans.json').write_text(json.dumps(result,indent=2)+'\n')
 if Path('loans.md').exists():txt+='\n'+Path('loans.md').read_text().strip()+'\n'
 return txt+'\n'
if __name__=='__main__': print(report())
