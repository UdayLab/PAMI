"""Makes the videos from build/video/lessons.json: a screen with an editor, a terminal and a browser, in which somebody types and talks.
usage: film.py part parts [--only key,key] [--silent] [--out folder]     --silent estimates the times, without a voice

A lesson is a list of steps; a step is what is said and what is done meanwhile. An action starts at its cue, some words of what is said, or when the
action before it has ended; the next step waits for both the voice and the hands."""
import base64,bisect,hashlib,json,pathlib,random,re,subprocess,sys,tempfile
import imageio_ffmpeg,numpy as np
from _paths import R,T,V
FF=imageio_ffmpeg.get_ffmpeg_exe(); FPS,RATE=12,24000; PROMPT='(pami-env) ~/tutorial$ '; silent='--silent' in sys.argv; SX,SY=1236/1104,650/580
def arg(name,default=None): return sys.argv[sys.argv.index(name)+1] if name in sys.argv else default
def sound(text):
    """The voice of a step, and the start of every character."""
    from voice import name,sentences
    X=[]; go=[]; end=0; Q=sentences(text)
    for i,y in enumerate(Q):
        if silent: n=len(y.split())/2.5+.15; x=np.zeros(int(n*RATE),'float32'); at=[n*j/len(y) for j in range(len(y))]
        else: raw=(V/'sentences'/(name(y)+'.wav')).read_bytes(); x=np.frombuffer(raw[raw.index(b'data')+8:],'<i2').astype('float32')/32768; at=json.load(open(V/'sentences'/(name(y)+'.json')))
        go+=[end+z for z in at]; X.append(x); end+=len(x)/RATE
        if i<len(Q)-1: go.append(end); g=int(.28*RATE); X.append(np.zeros(g,'float32')); end+=g/RATE
    assert len(go)==len(text),(text,); return np.concatenate(X),go,end
class Film:
    def __init__(s,d):
        s.d=d; s.K=[]; s.noise=[]; s.voices=[]; s.vtt=['WEBVTT\n']; s.t=0; s.rnd=random.Random(d['key']); s.files={}; s.images={}; s.out=''; s.tab=None; s.win='ide'; s.mouse=None; s.term=0; s.typed=[]
        s.set(0,win='ide',folder='tutorial',tabs=[],tab='',text='',kind='py',at=None,first=0,marked=[],picture=None,term=0,out='',prompt=d.get('prompt','unix'),focus='',shot=None,mouse=None,ring=None,title=None)
    def set(s,t,**k): s.K.append((round(t,3),k))
    def keys(s,t,text,room,put):
        """Types a text from t on; faster if there is little time. Returns the end."""
        cps=min(40,max(15,len(text)/room if room>.2 else 40)); gap=1/cps
        for i,c in enumerate(text):
            t+=gap*s.rnd.uniform(.55,1.45)*(1.7 if c in ' \n' else .9); put(t,i+1); s.typed.append(t)
            if c!=' ' or s.rnd.random()<.5: s.noise.append((t,'key'))
        return t
    def show(s,t,rows=None):
        text=s.files[s.tab]; room=(684-70-s.term-20)//32; lines=text.count('\n')+1; s.set(t,text=text,first=max(0,lines-room) if s.files.get(s.tab+'~') else 0,marked=rows or [])
    def act(s,a,t,room):
        do=a['do']; x=a.get('x')
        if do=='title': s.set(t,title=x); return t+.6
        if do=='ide': s.set(t,win='ide',title=None,mouse=None,ring=None); return t+.15
        if do=='open':
            s.tab=x; first=x not in s.files; s.files.setdefault(x,a.get('text','')); s.files[x+'~']=a.get('kind')=='py'
            tabs=[q for q in s.files if not q.endswith('~')]; s.set(t,win='ide',title=None,tabs=tabs,tab=x,kind=a.get('kind',''),picture=None,at=None,focus='',mouse=None); s.show(t); return t+.25
        if do=='picture':
            s.images[x]=R/x; s.files.setdefault(a['name'],''); s.set(t,win='ide',title=None,tabs=[q for q in s.files if not q.endswith('~')],tab=a['name'],picture=x,focus=''); return t+.3
        if do=='type':
            base=s.files[s.tab]; line=base.count('\n'); 
            def put(t,i): s.files[s.tab]=base+x[:i]; s.show(t); z=s.files[s.tab].split('\n'); s.set(t,at=[len(z)-1,len(z[-1])],focus='code')
            return s.keys(t,x,room,put)+.08
        if do=='mark': s.show(t,x); return t+.1
        if do=='term': s.term=x; s.set(t,term=x,win='ide',mouse=None,ring=None); s.tab and s.show(t); return t+.15
        if do=='clear': s.out=a.get('x') if x is not None else (PROMPT if s.d.get('prompt')!='win' else 'C:\\Users\\you> '); s.set(t,out=s.out,focus='term'); return t+.1
        if do=='cmd':
            base=s.out
            def put(t,i): s.out=base+x[:i]; s.set(t,out=s.out,focus='term',win='ide')
            t=s.keys(t,x,room,put)+.25; s.noise.append((t,'enter')); s.typed.append(t); s.out+='\n'; s.set(t,out=s.out); return t+.12
        if do=='out':
            L=x.split('\n'); t+=a.get('wait',.35)
            for i,l in enumerate(L): s.out+=l+('\n' if i<len(L)-1 else ''); s.set(t,out=s.out); t+=min(.09,a.get('time',1.3)/len(L))
            return t+.15
        if do=='web': s.win='web'; s.mouse=[640,420]; s.shot(t,x); s.set(t,win='web',mouse=s.mouse,focus=''); return t+.4
        if do=='point':                                                    # the mouse moves in a curve; web: in the coordinates of the page
            to=[22+x[0]*SX,52+x[1]*SY] if a.get('web') else x; a0=s.mouse or [900,560]; n=8; far=((to[0]-a0[0])**2+(to[1]-a0[1])**2)**.5
            if far>4:
                bend=s.rnd.uniform(-.12,.12)*far; dur=min(.75,.25+far/1600); n=max(3,int(dur*FPS))
                for i in range(1,n+1): u=i/n; e=u*u*(3-2*u); q=4*e*(1-e)*bend/ (far or 1); s.set(t+dur*u,mouse=[round(a0[0]+(to[0]-a0[0])*e-(to[1]-a0[1])*q),round(a0[1]+(to[1]-a0[1])*e+(to[0]-a0[0])*q)])
                t+=dur
            s.mouse=[round(to[0]),round(to[1])]; return t+.06
        if do=='click':
            s.noise.append((t,'click'))
            for i,z in enumerate((8,16,24,32)): s.set(t+i/FPS,ring=z)
            s.set(t+4/FPS,ring=None); return t+.1
        if do=='shot': s.shot(t,x); a.get('key') and (s.noise.append((t,'key')),s.typed.append(t)); return t+(a.get('wait',.12))
        if do=='wait': return t+x
        raise ValueError(do)
    def shot(s,t,x): s.images[x]=V/x; s.set(t,shot=x)
    def step(s,say,acts):
        t0=s.t; end=t0; at=None
        if say:
            x,at,n=sound(say); s.voices.append((t0,x)); end=t0+n; p=0
            from voice import sentences
            for q in sentences(say):
                i=say.index(q,p); p=i+len(q); s.vtt.append((t0+at[i],t0+(at[p] if p<len(say) else n),q))
        C=[]; p=0
        for a in acts:
            if a.get('cue'): i=say.find(a['cue'],p); assert i>=0,(s.d['key'],a['cue'],say[p:]); p=i; C.append(t0+at[i])
            else: C.append(None)
        t=t0
        for i,a in enumerate(acts):
            if C[i] is not None: t=max(t,C[i])
            nxt=next((c for c in C[i+1:] if c is not None),end); same=[b for b,c in zip(acts[i+1:],C[i+1:])]; k=0
            for b,c in zip(acts[i+1:],C[i+1:]):
                if c is not None: break
                k+=b['do'] in('type','cmd') and len(b['x'])
            z=len(a.get('x') or '') if a['do'] in('type','cmd') else 0; t=s.act(a,t,(nxt-t)*z/(z+k) if z else 0)
        s.t=max(t,end)+.3
    def audio(s):
        n=int((s.t+.4)*RATE); y=np.zeros(n,'float32'); r=np.random.default_rng(1)
        for t,x in s.voices: i=int(t*RATE); y[i:i+len(x)]+=x*.95
        def tap(ms,low,gain): m=int(ms*RATE/1000); z=r.standard_normal(m+low); z=np.convolve(z,np.ones(low)/low,'same')[:m]; return (z*np.exp(-np.arange(m)/(m/5))*gain).astype('float32')
        taps={'key':[tap(38,3+i%4,.030+.004*(i%3)) for i in range(9)],'enter':[tap(60,8,.10)],'click':[tap(22,2,.075)]}
        for j,(t,k) in enumerate(s.noise): x=taps[k][j%len(taps[k])]; i=int(t*RATE); x=x[:max(0,n-i)]; y[i:i+len(x)]+=x
        return np.clip(y,-1,1)
    def make(s,tab,f):
        s.K.sort(key=lambda k:k[0]); f.parent.mkdir(parents=True,exist_ok=True); w=pathlib.Path(tempfile.mkdtemp()); (w/'a.raw').write_bytes((s.audio()*32767).astype('<i2').tobytes())
        for n,p in s.images.items(): tab.evaluate("([n,d])=>{IMG[n]=d}",[n,'data:image/jpeg;base64,'+base64.b64encode(p.read_bytes()).decode()])
        q=subprocess.Popen([FF,'-y','-loglevel','error','-f','image2pipe','-framerate',str(FPS),'-c:v','mjpeg','-i','-','-f','s16le','-ar',str(RATE),'-ac','1','-i',str(w/'a.raw'),'-vf','format=yuv420p','-c:v','libx264','-preset','slow','-crf','27','-tune','animation','-g','240','-threads','2','-c:a','aac','-b:a','56k','-shortest','-movflags','+faststart',str(f)],stdin=subprocess.PIPE)
        state={}; i=0; last=None; pic=None; cache={}; typed=sorted(s.typed); poster=None; frames=int((s.t+.3)*FPS); drawn=0
        for n in range(frames):
            t=n/FPS
            while i<len(s.K) and s.K[i][0]<=t+1e-6: state.update(s.K[i][1]); i+=1
            j=bisect.bisect_right(typed,t); state['blink']=(j>0 and t-typed[j-1]<.45) or int(t*1.9)%2==0
            if state['focus']=='' or state['win']=='web' or state['title']: state['blink']=False
            k=json.dumps(state)
            if k!=last:
                last=k; pic=cache.get(k)
                if pic is None: tab.evaluate('s=>draw(s)',state); pic=tab.screenshot(type='jpeg',quality=92); drawn+=1; cache.clear() if len(cache)>40 else None; cache[k]=pic
            q.stdin.write(pic); poster=poster or pic
        q.stdin.close(); assert q.wait()==0; f.with_suffix('.jpg').write_bytes(poster)
        z=lambda t:f'{int(t//3600):02}:{int(t//60)%60:02}:{t%60:06.3f}'; from slides import written
        f.with_suffix('.vtt').write_text('\n'.join([s.vtt[0]]+[f'{z(a)} --> {z(b)}\n{written(x,s.d)}\n' for a,b,x in s.vtt[1:]]),encoding='utf-8')
        (V/'lengths').mkdir(exist_ok=True); (V/'lengths'/(s.d['file'].replace('/','__')+'.txt')).write_text(f'{frames/FPS:.1f}'); return frames/FPS,drawn
if __name__=='__main__':
    import time
    from playwright.sync_api import sync_playwright
    only=arg('--only'); only=only and only.split(','); out=pathlib.Path(arg('--out',R/'multimedia/videos')); part,parts=int(sys.argv[1]),int(sys.argv[2])
    with sync_playwright() as p:
        b=p.chromium.launch(channel='chrome')
        for i,d in enumerate(json.load(open(V/'lessons.json'))):
            if (only and d["key"] not in only) or i%parts!=part: continue
            t0=time.time(); s=Film(d); [s.step(x['say'],x['do']) for x in d['steps']]; tab=b.new_page(viewport={'width':1280,'height':720}); tab.goto((T/'screen.html').as_uri()); f=out/(d['file']+'.mp4'); n,drawn=s.make(tab,f); tab.close()
            print(d['key'],round(n),'s',round(f.stat().st_size/2**20,2),'MB',drawn,'pictures, made in',round(time.time()-t0),'s',flush=True)
        b.close()
