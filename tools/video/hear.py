"""Compares what a speech recogniser hears in a finished video with its captions. usage: hear.py video.mp4 ..."""
import re,sys,statistics
from faster_whisper import WhisperModel
m=WhisperModel('small.en',device='cpu',compute_type='int8',cpu_threads=4)
def sec(t): h,n,s=t.split(':'); return int(h)*3600+int(n)*60+float(s)
for f in sys.argv[1:]:
    C=[(sec(a),sec(b),t) for a,b,t in re.findall(r'(\S+) --> (\S+)\n(.+)',open(f[:-4]+'.vtt').read())]
    W=[w for s in m.transcribe(f,word_timestamps=True,beam_size=1)[0] for w in s.words]; k=lambda t:re.sub(r'\W','',t.lower()); D=[]
    for a,b,t in C:
        x=k(t.split()[0]); c=[w.start-a for w in W if k(w.word)==x and abs(w.start-a)<3]
        if c: D.append(min(c,key=abs))
    print(f.split('/')[-1],len(D),'of',len(C),'sentence starts found; difference median',round(statistics.median(D),2),'largest',round(max(D,key=abs),2),'s'); print(' '.join(w.word.strip() for w in W)[:900])
