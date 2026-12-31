"""Writes the lessons, what is said and what is done meanwhile, into build/video/lessons.json, and the scripts into multimedia/scripts.
usage: lessons.py [name,name]   (after runs.py and browser.py; families.txt, ideas.txt and lessonsGeneral.py hold the words)"""
import glob,json,pathlib,re,sys,textwrap
from _paths import R,T,V
from words import F,I,SAY,join,reg,spoken,n
from runs import FILE
from film import PROMPT
A=lambda do,x=None,cue=None,**k:dict(do=do,**({'x':x} if x is not None else {}),**({'cue':cue} if cue else {}),**k)
def describe(m,head):
    """What a line of the example file means, in words."""
    l=head.split('\n')[0]; fam=m['family']
    if fam=='AssociationRules': return 'It holds frequent patterns and their supports, which another algorithm of PAMI has saved.'
    if fam=='contiguousFrequentPattern': return 'Each row holds one DNA sequence.'
    if l.startswith('t #'): return 'A line with T starts a new graph. The lines with V are its nodes, and the lines with E are its edges.'+(' The last number of an edge is its probability.' if fam=='uncertainGraphMining' else '')
    if m['output']=='binary': return 'Every column is an item. One means that the item is in the transaction, and zero means that it is not.'
    if '-1' in l.split(): return 'Each line is one sequence. Minus one ends a step, and minus two ends the sequence.'
    if m['kind']=='sequence' or fam=='sequentialPatternMining' or 'equence' in fam: return 'Each line is one sequence, and a colon separates its steps.'
    time=m['kind'].startswith('temporal'); start='Each line starts with the time. Then come ' if time else 'Each line is one transaction. It holds '
    if re.search(r'\w\([\d.]+\)',l): return start+'the items, each with its probability in brackets.'
    k=l.count(':')
    if k==2: return start+'the items, their total utility, and the utility of every item.'
    if k==1: return start+('the fuzzy items, and the degree of every item.' if 'uzzy' in m['kind'] else 'the items, and the probability of every item.')
    return start+'the items.'
SECOND=dict(nFile='This second file says which items are neighbours.',wFile='This second file holds the weight of every item.',MIS='This second file holds the minimum support of every item.')
def browserSteps(m,g):
    """What is said and done in the browser, from the recorded steps."""
    folder='gui/'+m['key'].replace('/','__')+'/'; S=g['steps']; pic=lambda s:folder+s['shot']; go=lambda s,cue=None:[A('point',s['at'],cue,web=True)]; hit=lambda s,cue=None:go(s,cue)+[A('click'),A('shot',pic(s))]; by={}
    for s in S: by.setdefault(s['do'],[]).append(s)
    adds=by['add']; out=[('I can do this without a program, too. I start PAMI in my browser.',[A('ide'),A('term',560),A('clear'),A('cmd','python -m PAMI.gui','I start'),A('web',pic(by['start'][0]))])]
    out.append(('I click Add file, and choose my file.'+(' Then I add the second file.' if len(adds)>1 else ''),hit(adds[0],'click Add file')+(hit(adds[1],'Then I add') if len(adds)>1 else [])))
    if 'kind' in by: out.append(('PAMI must know the kind of my data, so I click the file, choose the kind, and click Apply.',hit(by['kind'][0],'I click the file')+hit(by['setKind'][0],'choose the kind')+hit(by['apply'][0],'and click Apply')))
    say=spoken(m['name']); acts=hit(by['open'][0],'Run an algorithm')+hit(by['family'][0],'choose the patterns')+hit(by['algorithm'][0],'and '+say)
    out.append((f'Now I click Run an algorithm. I choose the patterns, and {say}.',acts))
    typed=[]
    for s in S:
        if s['do']=='value': typed+=go(s)+[A('click'),A('shot',pic(s),key=True)]
        if s['do']=='key': typed.append(A('shot',pic(s),key=True))
    typed and typed[0].update(cue='type the')
    out.append((('I type the values, and click Run.' if typed else 'Then I click Run.'),typed+hit(by['run'][0],'click Run')))
    k=g['patterns']; agrees='agrees with the definition' in g['text']
    out.append((f'After a moment, I see {"the pattern" if k==1 else f"all {k} patterns"}.'+(' PAMI has also checked them.' if agrees else '')+' I can search or save them.',[A('shot',pic(by['result'][0]),'I see'),A('point',[420,250]),A('shot',pic(by['table'][0]),'I can search')])); return out
def lesson(m,row,d):
    fam=F[m['family']]; e=reg[m['module']+'.'+m['cls']]; name=m['name']; say=spoken(name); title=n.FAMILIES[m['family']][0]; gpu=m['backend']=='cuda'; spark=m['backend']=='spark'; rules=m['family']=='AssociationRules'; val=m['values']; S=[]; step=lambda t,*a:S.append((t,list(a)))
    kinds={'closed':'closed ','maximal':'maximal ','topk':'top k '}.get(m['output'],''); where=' on an NVIDIA graphics card' if gpu else ' with Apache Spark' if spark else ''
    step(f'Hello, and welcome. Today I show you {say}.',A('title',[name,title]))
    step(f'It is an algorithm of the Python library PAMI, and it finds {kinds}{fam[0]}{where}.',A('open','tutorial.py',kind='py'),A('type',f'# {name}: {kinds}{title[0].lower()+title[1:]}{where}\n','It is an'))
    image=f'finalSphinxDocs/images/patterns/{m["family"]}.jpg'
    step(f'What are {fam[0]}? {fam[1]} {fam[2]}',A('picture',image,name='patterns.jpg'),A('point',[330,400],fam[1]),A('point',[655,400]),A('point',[1000,400]),A('point',[1000,470],fam[2]))
    L=re.split(r'(?<=[.!?]) (?=[A-Z])',I[row['key']]); note=lambda x:''.join(textwrap.fill(written(x.replace('three P growth','3PGrowth').replace('G F S P miner','GFSPminer').replace('F S P growth','FSPGrowth'),m),82,initial_indent='# - ',subsequent_indent='#   ')+'\n')
    step('So how does it work? '+' '.join(L),A('open','tutorial.py',kind='py'),A('type','#\n# How it works\n','how does'),*[A('type',note(x),x) for x in L])
    data=(d/val['iFile']).read_text().rstrip('\n'); lines=data.split('\n'); second=[a for a in val if a in FILE]
    step('This is my example file. '+describe(m,data),A('open',val['iFile'],text='\n'.join(lines[:16]+(['...'] if len(lines)>16 else []))),A('mark',[0],describe(m,data).split('.')[0]))
    for a in second: step(SECOND[a],A('open',val[a],text=(d/val[a]).read_text().rstrip('\n')[:700]))
    need={'pyspark':'spark','cupy':'gpu','pycuda':'gpu','cudf':'gpu','numba':'fast'}.get(row['needs']); pip=f'pip install -q "pami[{need}]"' if need else 'pip install -q pami'
    step('First, I install PAMI.'+({'spark':' I need the option spark, and Java.','gpu':' I need the option G P U.','fast':' I need the option fast.'}.get(need,'')),A('open','tutorial.py',kind='py'),A('term',190),A('clear'),A('cmd',pip,'I install'),A('out',PROMPT,wait=.9))
    # the program, typed as it is explained
    P=m['program'].rstrip('\n'); top,rest=P.split('\n\n',1); call=rest.split('\nminer.mine(')[0]; mine='miner.mine('+rest.split('\nminer.mine(')[1].split('\n')[0]; last=rest.split('\n\n')[1]; one,two=last.split('\n')
    pieces=[]; at=0; B=m['arguments']; names=[a for a in val if a!='iFile' and m['cls']!='Muse']; words=[SAY[a] for a in names]
    for i,b in enumerate(B): j=call.index(b,at)+len(b); pieces.append(call[at:j]); at=j
    tail=call[at:]; order=[a for a in list(val)]; cues=['give it']+words
    if len(pieces)>len(cues): pieces[len(cues)-1:]=[''.join(pieces[len(cues)-1:])]            # the separator is typed with the last value
    pieces[-1]+=tail+'\n'
    step('Now I write the program. I import the class.',A('type','\n'+top+'\n\n','I import'))
    step('Then I create the miner, and give it '+('my file of patterns' if rules else 'my file')+((', '+join(words)) if len(words)>1 else (' and '+words[0] if words else ''))+'.',*[A('type',x,c) for x,c in zip(pieces,cues)])
    step('I call mine, with the minimum support.' if m['cls']=='Muse' else 'I call mine, and PAMI does the work.',A('type',mine+'\n\n','I call'))
    what='rules' if rules else 'patterns'; step(f'At the end, I print the {what}, and save them in a file.',A('type',one+'\n','I print'),A('type',two,'and save'))
    k=m.get('patterns')
    if gpu and k is None:
        doc=[(s,w) for s,w in row['example'] if w and 'successfully' not in w]
        step('I start the program with this command. My computer here has no NVIDIA graphics card. So I show you the example from the documentation instead.',A('term',300),A('cmd','python tutorial.py','I start'),*([A('open','documentation.txt',text='Example in the documentation of PAMI\n\n'+doc[0][0]+doc[0][1][:900],cue='So I show')] if doc else []))
    else:
        O=m['printed'].rstrip('\n').expandtabs(8).split('\n'); O=O[:15]+(['...'] if len(O)>15 else [])
        found='and here is the result' if m['family']=='highUtilityPatternsInStreams' or k is None else f'and PAMI finds {k} {what[:-1] if k==1 else what}'
        step(('My program needs an NVIDIA graphics card, so I run it on a computer that has one.' if gpu else 'Let us run it.')+f' It works, {found}.',A('term',360),A('clear'),A('cmd','python tutorial.py','I run it' if gpu else 'run it'),A('out','\n'.join(O)+'\n'+PROMPT,wait=1.2 if not spark else 2.5))
        try: saved=(d/m['saved']).read_text().rstrip('\n').split('\n')
        except Exception: saved=None
        if saved: step('And this is the file that I have saved.',A('cmd',f'head -5 {m["saved"]}','this is'),A('out','\n'.join(x[:100] for x in saved[:5])+'\n'+PROMPT))
        g=V/'gui'/m['key'].replace('/','__')/'steps.json'; g=json.load(open(g)) if g.exists() else None
        if g and g['status']=='ok':
            for t,a in browserSteps(m,g): step(t,*a)
    if m.get('agent') and 'COMPLETED' in str(m['agent']):
        G=m['agent']; plan=G[0][1].strip('\n').split('\nApprove?')[0]; q=lambda x:f'"{x}"' if re.search(r'\s',x) else x; c='python -m PAMI.agent '+' '.join(q(x) for x in m['agentCommand']); body=textwrap.fill(plan,102); end=G[2][1].rstrip('\n'); sure='certificate: certified' in end
        step('There is also an agent. It chooses the algorithm for me. I give it my file, the kind of pattern, and the values.',A('ide'),A('term',650),A('clear'),A('cmd',c,'I give it'))
        step('It shows me its plan. I read it, and I agree.',A('out','\n'+body+'\nApprove? [y/N] '),A('cmd','y','I agree'))
        step('It has mined the patterns, and checked them.'+(' Nothing is wrong, and nothing is missing.' if sure else '')+(' If I add the option G P U, it may also use the graphics card.' if gpu else ' If I add the option spark, it may also use Apache Spark.' if spark else ''),A('out',end+'\n'+PROMPT))
    step('That is all. The documentation explains every parameter, and has a notebook to try. Thank you for watching.',A('ide'),A('term',0),A('open','tutorial.py',kind='py'),A('type','\n\n# Documentation: pami-1.readthedocs.io','The documentation'),A('type','\n# Notebooks: github.com/UdayLab/PAMI','a notebook'))
    v=row['variant'] or ''; return dict(key=row['key'],file=f'{m["family"]}/{v+"_" if v else ""}{name}',name=name,cls=m['cls'],module=m['module'],family=m['family'],title=title,steps=[dict(say=t,do=a) for t,a in S])
from slides import written
def script(d):
    words=sum(len(s['say'].split()) for s in d['steps']); f=R/'multimedia/scripts'/(d['file']+'.md'); f.parent.mkdir(parents=True,exist_ok=True)
    head=f'# {d["name"]}: {d["title"][0].lower()+d["title"][1:]}' if d['family']!='general' else f'# {d["title"]}'; t=[head,'',f'{words} words. The left column is spoken; the right column is typed at the same time.','','| Spoken | On the screen |','|---|---|']; c=lambda x:x.replace('|','\\|').replace('\n','<br>')
    for s in d['steps']: t.append(f'| {c(s["say"])} | '+'<br>'.join(f'`{c(a["x"].strip()).replace("<br>","` <br> `")}`' for a in s['do'] if a['do'] in('type','cmd') and a['x'].strip())+' |')
    f.write_text('\n'.join(t)+'\n',encoding='utf-8'); return words
if __name__=='__main__':
    only=sys.argv[1].split(',') if len(sys.argv)>1 else None; D=[]
    for f in sorted(glob.glob(str(V/'runs/*/run.json'))):
        m=json.load(open(f)); 
        if only and m['name'] not in only: continue
        D.append(lesson(m,json.load(open(V/'data'/pathlib.Path(f).parent.name/'row.json')),pathlib.Path(f).parent))
    try: from lessonsGeneral import general; D=(general() if not only or 'general' in only else [])+D
    except ImportError: print('without the general lessons')
    if not only:                                                          # 001_whatIsPAMI, ..., in the order of the documentation
        place={e.module+'.'+e.cls:i for i,e in enumerate(n.algorithmEntries())}; D.sort(key=lambda d:(-1,d['key']) if d['family']=='general' else (place[d['module']+'.'+d['cls']],d['key']))
        for i,d in enumerate(D,1): d['file']=f"{i:03}_{re.sub(r'^[0-9]+_','',d['name'])}"
    W=[script(d) for d in D]; (V/'lessons.json').write_text(json.dumps(D,indent=1)); Q={s['say'] for d in D for s in d['steps']}; print(len(D),'lessons, words',min(W),sorted(W)[len(W)//2],max(W))
