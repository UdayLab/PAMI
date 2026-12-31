"""Writes multimedia/videos.json, the list of the videos that exist, for tools/docs/videos.py. usage: listing.py"""
import json
from _paths import R,V
L=[]
for d in json.load(open(V/'lessons.json')):
    if not (R/'multimedia/videos'/(d['file']+'.mp4')).exists(): print('missing:',d['file']); continue
    item=dict(file=d['file'],title=d['title'] if d['family']=='general' else d['name'],seconds=float((V/'lengths'/(d['file'].replace('/','__')+'.txt')).read_text()),family=d['family'])
    L.append(item|({} if d['family']=='general' else dict(module=d['module'],cls=d['cls'])))
(R/'multimedia/videos.json').write_text('[\n'+',\n'.join(json.dumps(i) for i in L)+'\n]\n'); print(len(L),'videos')
