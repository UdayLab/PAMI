"""The real runs that the videos show: the example files of every algorithm, the program tutorial.py and what it prints, a session of the chat, and
a session of the agent. usage: runs.py part parts [name,name]"""
import ast,fcntl,glob,json,os,pathlib,pty,re,select,shutil,struct,subprocess,sys,termios,time
from _paths import R,T,V
import pandas as pd
from tofile import write
from PAMI.agent._registry import registry
from PAMI.chat._mining import FAMILIES
KINDS=('transactional','temporal','utility','temporalUtility','fuzzy','temporalFuzzy','uncertain','temporalUncertain','sequence','graph')
KIND={f:v[1] for f,v in FAMILIES.items()}|{'geoReferencedPeriodicFrequentPattern':'temporal','georeferencedPartialPeriodicPattern':'temporal','georeferencedFrequentSequencePattern':'sequence','sequentialSpatialPattern':'sequence','weightedFrequentNeighbourhoodPattern':'utility'}
FILE=dict(nFile='neighbours.txt',wFile='weights.txt',MIS='minimumSupports.txt'); ENV={'PYTHONPATH':str(R),'PYTHONDONTWRITEBYTECODE':'1','PYSPARK_PYTHON':sys.executable,'PYSPARK_DRIVER_PYTHON':sys.executable,'SPARK_LOCAL_IP':'127.0.0.1','TERM':'xterm','PYTHONWARNINGS':'ignore'}
CACHE=V/f'cache{os.getpid()}'
def session(cmd,cwd,answers,limit=90):
    """A command in a terminal of 104 columns: answers=[(text to wait for, what is typed)]; returns [[out or in, text], ...]"""
    pid,fd=pty.fork()
    if pid==0: os.chdir(cwd); os.environ.update(ENV,PAMI_CACHE=str(CACHE)); time.sleep(.3); os.execvp(cmd[0],cmd)
    fcntl.ioctl(fd,termios.TIOCSWINSZ,struct.pack('HHHH',40,104,0,0)); log=[]; new=''; t=time.time(); A=list(answers)
    while time.time()-t<limit:
        if select.select([fd],[],[],.25)[0]:
            try: x=os.read(fd,65536).decode('utf8','replace')
            except OSError: break
            if not x: break
            new+=x
        elif A and A[0][0] in new: log+=[['out',new],['in',A[0][1]]]; new=''; os.write(fd,(A.pop(0)[1]+'\n').encode())
    log.append(['out',new])
    try: os.kill(pid,9)
    except OSError: pass
    os.waitpid(pid,0); return clean(log)
def clean(log):
    """Without the echo of what was typed and the lines that a progress display overwrites."""
    r=[]; typed=None
    for k,x in log:
        if k=='in': typed=x; r.append([k,x]); continue
        x=x.replace('\r\n','\n')
        if typed is not None: x=x[x.find('\n')+1:] if '\n' in x else ''
        x='\n'.join(l.split('\r')[-1] for l in x.split('\n')); x=re.sub(r'\x1b\[[0-9;?]*[A-Za-z]','',x); x=re.sub(r'/tmp/\S*/cache\d*/','~/.pami/',x); r.append([k,x]); typed=None
    return r
def prepare(f,e):
    """The files of the example, with tabs, and what the algorithm is given: (folder, database, {parameter: value})."""
    r=json.load(open(f)); src=pathlib.Path(f).parent; d=V/'runs'/src.name; shutil.rmtree(d,ignore_errors=True); d.mkdir(parents=True); P=[p['name'] for p in e['parameters'] if p['name']!='self']; val={}; sep=None
    for i,(name,code,v) in enumerate(r['args']):
        name=name or P[i]; name={'maxIAT':'maxPer','oFile':'outFile'}.get(name,name)
        if isinstance(v,dict): x='database.txt' if name=='iFile' or name==P[0] else FILE.get(name,name+'.txt'); write(pd.read_pickle(src/f'arg_{code}.pkl'),str(d/x)); val[name]=x; continue
        try: v=ast.literal_eval(v)
        except Exception: pass
        if name=='sep': sep=v; continue
        if isinstance(v,str) and (src/v).exists():
            x=FILE.get(name,{'graph':'graphs.txt'}.get(('fuzzy' if r['cls']=='FuzzyCMine' else KIND[r['family']]),'frequentPatterns.txt' if r['family']=='AssociationRules' else 'database'+pathlib.Path(v).suffix)); shutil.copy(src/v,d/x); v=x
        val[name]=v
    if sep==' ' and ('fuzzy' if r['cls']=='FuzzyCMine' else KIND[r['family']])!='graph':
        for x in d.glob('*.txt'): x.write_text(x.read_text().replace(' ','\t'))
        sep=None
    usual=next((p['default'] for p in e['parameters'] if p['name']=='sep'),'\t')
    if sep is None and usual!='\t': sep='\t'
    if r['cls']=='Muse': val['minSup']=0.25
    return r,d,val,sep
def program(r,val,sep):
    q=lambda v:json.dumps(v) if isinstance(v,str) else repr(v); muse=r['cls']=='Muse'; A=[('' if r['family']!='contiguousFrequentPattern' else 'iFile=')+q(val['iFile'])]+[f'{k}={q(v)}' for k,v in val.items() if k!='iFile' and not muse]+([f'sep={q(sep)}'] if sep else [])
    table='getPatternsAsDataFrame' in (r.get('methods') or ['getPatternsAsDataFrame']); call=f'miner = {r["cls"]}('+', '.join(A)+')'
    if len(call)>74: call=f'miner = {r["cls"]}('+(',\n'+' '*(len(r['cls'])+9)).join(A)+')'
    out='rules.txt' if r['family']=='AssociationRules' else 'patterns.txt'
    return f'from {r["module"]} import {r["cls"]}\n\n{call}\nminer.mine({"minSup=0.25" if muse else ""})\n\n'+(f'print(miner.getPatternsAsDataFrame())' if table else 'print(miner.getPatterns())')+f'\nminer.save("{out}")\n',A,out
if __name__=='__main__':
    (CACHE/'answers').mkdir(parents=True); shutil.copy(V/'terms.json',CACHE/'answers/terms.json')    # the terms of use, accepted once
    reg={e['id']:e for e in registry().values()}; part,parts=int(sys.argv[1]),int(sys.argv[2]); only=sys.argv[3].split(',') if len(sys.argv)>3 else None; py=sys.executable
    for k,f in enumerate(sorted(glob.glob(str(V/'data/*/row.json')))):
        r0=json.load(open(f)); e=reg[r0['module']+'.'+r0['cls']]; first=True
        if k%parts!=part or (only and r0['name'] not in only): continue
        r,d,val,sep=prepare(f,e); text,A,out=program(r,val,sep); (d/'tutorial.py').write_text(text); m=dict(key=r['key'],name=r['name'],cls=r['cls'],module=r['module'],family=r['family'],output=e['output'],backend=e['backend'],values=val,sep=sep,arguments=A,program=text,saved=out,kind=('fuzzy' if r['cls']=='FuzzyCMine' else KIND[r['family']]))
        if e['backend']!='cuda':
            q=subprocess.run([py,'tutorial.py'],cwd=d,capture_output=True,text=True,timeout=170,env={**os.environ,**ENV},stdin=subprocess.DEVNULL); m.update(code=q.returncode,printed=q.stdout,error=q.stderr[-500:] if q.returncode else '')
            count=text.split('\nprint(')[0]+'\nprint("N",len(miner.getPatterns()))'; z=subprocess.run([py,'-c',count],cwd=d,capture_output=True,text=True,timeout=170,env={**os.environ,**ENV},stdin=subprocess.DEVNULL); m['patterns']=int(z.stdout.split('N ')[-1]) if 'N ' in z.stdout else None
            files=[v for k,v in val.items() if k in FILE]; run='/run D1 '+r['cls']+' '+' '.join(f'{a}={"D2" if a in FILE else v}' for a,v in val.items() if a not in('iFile','outFile','numWorkers','threads'))
            m['chatCommand']=run; kindly=[('you>',f'/kind D1 {m["kind"]}')] if m['kind'] in KINDS and m['kind'] not in('transactional','temporal') else []
            m['chat']=session([py,'-m','PAMI.chat',val['iFile'],*files],d,kindly+[('you>',run),('new values','y'),('you>','/quit')],100)
        if first:
            c=['--database',val['iFile'],'--family',r['family']]+(['--output',e['output']] if e['output']!='all' else [])+([] if m['kind'] not in KINDS or m['kind'] in('transactional','temporal') else ['--kind',('fuzzy' if r['cls']=='FuzzyCMine' else KIND[r['family']])])+(['--sep',sep] if sep and sep!='\t' else [])+[x for a,v in val.items() if a not in('iFile','threads','numWorkers') for x in('--'+a,str(v))]
            m['agentCommand']=c; m['agent']=session([py,'-m','PAMI.agent',*c],d,[('Approve?','y')],170)
            if 'give kind=' in str(m['agent']): m['agentCommand']=c=c+['--kind',FAMILIES[r['family']][1]]; m['agent']=session([py,'-m','PAMI.agent',*c],d,[('Approve?','y')],170)
        (d/'run.json').write_text(json.dumps(m,indent=1)); print(r['name'],m.get('code'),m.get('patterns'),'patterns' in str(m.get('chat')),'COMPLETED' in str(m.get('agent')) if first else '-',m.get('error','')[-150:].replace('\n',' '),flush=True)
