"""Speaks the scripts with a free voice on this computer (Kokoro-82M, Apache 2.0), and notes when every character is spoken.
usage: voice.py part parts [--only key,key]   speaks every different sentence once, into build/video/sentences
Needs pip install kokoro soundfile, on Python 3.10 to 3.12."""
import hashlib,json,re,sys,time,warnings
import numpy as np
try: import soundfile
except ImportError: pass
from _paths import R,T,V
warnings.filterwarnings('ignore'); RATE,VOICE=24000,'af_heart'; Z=V/'sentences'; A=V/'audio'; Z.mkdir(exist_ok=True); A.mkdir(exist_ok=True)
D=json.load(open(V/'lessons.json')); name=lambda t:hashlib.sha256((VOICE+SAY_VERSION+t).encode()).hexdigest()[:20]
SAY={'PAMI':'pˈæmi','ECLAT':'ˌAklˈɑ','Eclat':'ˌAklˈɑ','CUDA':'kˈudə','cuda':'kˈudə','PyCUDA':'pˌIkˈudə','FIM':'fˈɪm','TSPIN':'tˌi spˈɪn','Topk':'tˌɑpkˈA'}; SAY_VERSION='3'
def sentences(t): return re.split(r'(?<=[.!?]) (?=[A-Z])',t)
def marked(t):
    t=re.sub(r'\b('+'|'.join(SAY)+r')\b',lambda m:f'[{m[1]}](/{SAY[m[1]]}/)',t)
    return re.sub(r'\bA\b(?= [A-Z]\b)|(?<=\b[A-Z] )A\b','[A](/ˈA/)',t)              # the letter, not the article
def speak(p,t):
    """The sound of a sentence without the silence around it, and the start of every character in seconds."""
    parts=[]; at=[None]*len(t); pos=0; shift=0
    for r in p(marked(t),voice=VOICE,speed=.98):
        x=r.audio.numpy(); parts.append(x)
        for k in r.tokens:
            i=t.find(k.text,pos); assert i>=0,(t,k.text); pos=i+len(k.text)
            if k.start_ts is not None: 
                for j in range(len(k.text)): at[i+j]=shift+k.start_ts+(k.end_ts-k.start_ts)*j/len(k.text)
        shift+=len(x)/RATE
    x=np.concatenate(parts); loud=np.flatnonzero(np.abs(x)>.01); a,b=max(0,loud[0]-int(.04*RATE)),min(len(x),loud[-1]+int(.1*RATE)); T=(b-a)/RATE; last=0
    for i in range(len(at)): last=at[i]=min(T,max(last,(at[i]-a/RATE) if at[i] is not None else last))
    return x[a:b],at
if __name__=='__main__':
    import torch; from kokoro import KPipeline
    torch.set_num_threads(4); part,parts=int(sys.argv[1]),int(sys.argv[2]); only=sys.argv[sys.argv.index('--only')+1].split(',') if '--only' in sys.argv else None
    L=[]; [L.append(y) for d in D if not only or d['key'] in only for s in d['steps'] for y in sentences(s['say']) if y not in L]; todo=[y for i,y in enumerate(L) if i%parts==part and not (Z/(name(y)+'.json')).exists()]
    p=KPipeline(lang_code='a',repo_id='hexgrad/Kokoro-82M'); t0=time.time(); total=0
    for i,y in enumerate(todo):
        x,at=speak(p,y); total+=len(x)/RATE; soundfile.write(Z/(name(y)+'.wav'),x,RATE); (Z/(name(y)+'.json')).write_text(json.dumps(at))
        if i%25==24 or i==len(todo)-1: print(i+1,'of',len(todo),round(total),'s spoken in',round(time.time()-t0),flush=True)
