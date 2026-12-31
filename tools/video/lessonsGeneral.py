"""The lessons on installation and first steps. A step is what is said, and what is done meanwhile; see film.py."""
import json,pathlib,re,textwrap
from _paths import R,T,V
from film import PROMPT
A=lambda do,x=None,cue=None,**k:dict(do=do,**({'x':x} if x is not None else {}),**({'cue':cue} if cue else {}),**k)
WIN='C:\\Users\\you> '; WINV='(pami-env) C:\\Users\\you> '; MAC='~/tutorial$ '
N=lambda x,cue=None:A('type','- '+x+'\n',cue)                              # a note
C=lambda x,cue=None:A('cmd',x,cue)                                          # a command
O=lambda x='',prompt=PROMPT,**k:A('out',(x+'\n' if x else '')+prompt,**k)   # what the computer answers
NOTES=A('open','notes.md',kind='md'); FULL=[A('ide'),A('term',650)]
def picture(x,name='picture.jpg'): return A('picture',x,name=name)
def head(title): return A('open','notes.md',kind='md'),A('type',f'# {title}\n\n')
END=('Thank you for watching.',[A('wait',.3)])
def general():
    show=(V/'setup/show.txt').read_text().split('\n'); shown='\n'.join(show[:2]); chat=json.load(open(V/'setup/chat.json')); agent=json.load(open(V/'setup/agent.json')); wrap=lambda t:'\n'.join(textwrap.fill(l,102) for l in t.split('\n'))
    find="This computer\n  Operating system: Ubuntu 22.04.5 LTS (Linux-x86_64)\n  Memory: 31.3 GiB, of which 9.8 GiB are available\n  GPU: none found\n\nLanguage models on this computer\n  none found\n"; setup=find+"\nLanguage models:\n  1  Download a free open-weight model that runs on this computer\n  2  Add an API (Claude, OpenAI, Gemini and others; paid, with your own account),\n     another server or a plugin\nNumber (Enter: none): "
    gui=json.load(open(V/'gui/frequentPattern__basic__FPGrowth/steps.json')); G='gui/frequentPattern__basic__FPGrowth/'; first={}
    for s in gui['steps']: first.setdefault(s['do'],s)
    hit=lambda k,cue=None:[A('point',first[k]['at'],cue,web=True),A('click'),A('shot',G+first[k]['shot'])]
    keys=[A('point',first['value']['at'],'type the value',web=True),A('click')]+[A('shot',G+s['shot'],key=True) for s in gui['steps'] if s['do'] in('value','key')]
    base='import pandas as pd\n\nbaskets = pd.DataFrame({"Transactions": [\n'; rows=['    ["bread", "milk", "butter"],\n','    ["bread", "milk"],\n','    ["bread", "butter", "jam"],\n','    ["milk", "cereal"],\n','    ["bread", "milk", "butter", "jam"],\n']
    P=lambda i:chat[i][1].rstrip('\n'); run=re.sub(r'^Running.*\n','',P(4))
    L=[
    ('01_whatIsPAMI','What is PAMI?','unix',[
      ('PAMI is a free library that finds patterns in data.',[*head('PAMI: From Data to Discovery')]),
      ('It answers questions such as these. What is bought together? Which streets are congested at the same time? And which symptoms return regularly?',[N('What is bought together?','What is bought'),N('Which streets are congested at the same time?','Which streets'),N('Which symptoms return regularly?','And which')]),
      ('It has 158 algorithms for 47 families of patterns. They read transactions, times, places, sequences, graphs, and more.',[picture('images/pamiOverview.jpg','overview.jpg'),A('point',[640,300]),A('point',[800,480],'They read')]),
      ('You can use it in three ways. Beginners click in the browser. Or you ask an agent, in your own words. And programmers call the algorithms from Python.',[A('open','notes.md',kind='md'),A('type','\n## Three ways to use it\n\n','three ways'),N('In the browser:  python -m PAMI.gui','Beginners'),N('With the agent:  python -m PAMI.chat','Or you ask'),N('In Python:       from PAMI...','And programmers')]),
      ('The agent goes step by step, from your question to a checked result. A language model only advises. PAMI computes the patterns, and you approve every run.',[picture('images/pamiArchitecture.jpg','architecture.jpg'),A('point',[400,280]),A('point',[640,420],'A language model'),A('point',[900,420],'PAMI computes')]),
      ('Everything is free, on the website of PAMI. Start with the video on installation.',[A('open','notes.md',kind='md'),A('type','\nudaylab.github.io/PAMI\n','on the website')])]),
    ('02_installWindows','Install PAMI on Windows','win',[
      ('You need Python, version three point ten or later. I open python dot org, download Python, and start the installer.',[*head('Install Python'),N('Python 3.10 or later','You need'),N('python.org/downloads','I open')]),
      ('Here, one step is important. Tick the box Add python dot e x e to path. Then click Install now.',[N('Tick "Add python.exe to PATH"','Tick'),N('Click "Install Now"','Then click')]),
      ('Now I press the Windows key, type c m d, and open the Command Prompt. I check that Python works.',[*FULL,A('clear',WIN),C('py --version','I check'),O('Python 3.12.4',WIN)]),
      ('I make an environment. It keeps the packages of PAMI apart from others. This takes a moment. Then I activate it.',[C('py -m venv pami-env','I make'),O(prompt=WIN,wait=2),C('pami-env\\Scripts\\activate','Then I activate'),O(prompt=WINV)]),
      ('Now I install PAMI, and ask for its version.',[C('python -m pip install -q pami','I install'),O(prompt=WINV,wait=1.5),C('python -m pip show pami','and ask'),O(shown,WINV)]),
      ('I see a version, so everything is ready. This command starts PAMI in the browser. When I come back another day, I only activate the environment again.',[C('python -m PAMI.gui','This command')])]),
    ('03_installMacLinux','Install PAMI on macOS and Linux','unix',[
      ('You need Python, version three point ten or later. I open a terminal, and check my version.',[*FULL,A('clear',MAC),C('python3 --version','check'),O('Python 3.10.12',MAC)]),
      ('If yours is missing or too old, get it from python dot org on a Mac, or from the package manager on Linux.',[]),
      ('I make an environment. It keeps the packages of PAMI apart from others. Then I activate it.',[C('python3 -m venv pami-env','I make'),O(prompt=MAC,wait=1.5),C('source pami-env/bin/activate','Then I activate'),O()]),
      ('On Ubuntu and Debian, the first command may fail. Then install this package, and try again.',[C('sudo apt install python3-venv','Then install'),A('out',PROMPT,wait=.8)]),
      ('Now I install PAMI, and ask for its version.',[C('python -m pip install -q pami','I install'),O(wait=1.5),C('python -m pip show pami','and ask'),O(shown)]),
      ('I see a version, so everything is ready. This command starts PAMI in the browser. When I come back another day, I only activate the environment again.',[C('python -m PAMI.gui','This command')])]),
    ('04_options','Options, updates and Google Colab','unix',[
      ('The normal installation is enough for most people. Options in square brackets add more. For example, formats reads Excel and Parquet files, maps draws maps, and fast adds compiled algorithms.',[*FULL,A('clear'),C('pip install -q "pami[formats]"','formats reads'),O(),C('pip install -q "pami[maps]"','maps draws'),O(),C('pip install -q "pami[fast]"','and fast'),O()]),
      ('For NVIDIA graphics cards, there is the option G P U. It also needs the CUDA toolkit. For Apache Spark, there is the option spark. It also needs Java.',[C('pip install "pami[gpu]"      # NVIDIA card and CUDA','there is the option G'),O(),C('pip install "pami[spark]"    # Java 17 or later','there is the option spark'),O()]),
      ('To update PAMI, I add the word upgrade.',[C('pip install -q --upgrade pami','I add'),O()]),
      ('You can also try every algorithm without an installation. Open its notebook in Google Colab. You only need a Google account.',[*head('Without an installation'),N('github.com/UdayLab/PAMI/blob/main/notebooks/README.md','Open its'),N('Click "Open in Colab"','You only')]),
      ('And if something fails? Read the last line of the message first. Then look at the help page, or ask in the discussions on GitHub.',[A('type','\n# If something fails\n\n','And if'),N('Read the last line of the message','Read'),N('Help: udaylab.github.io/PAMI','Then look'),N('Ask: github.com/UdayLab/PAMI/discussions','or ask')])]),
    ('05_firstPatterns','Your first patterns in Python','unix',[
      ('We start with five receipts from a shop. I type them as a table. Each list holds the products of one receipt.',[A('open','first.py',kind='py'),A('type',base+rows[0],'We start'),A('type',''.join(rows[1:])+']})\n','Each list')]),
      ('Then I import the algorithm F P growth.',[A('type','\nfrom PAMI.frequentPattern.basic.FPGrowth import FPGrowth\n\n','I import')]),
      ('I give it the data, and the minimum support. Three means: in at least three receipts. Then I call mine.',[A('type','miner = FPGrowth(baskets','I give'),A('type',', minSup=3)\n','and the minimum'),A('type','miner.mine()\n','Then I call')]),
      ('I print the patterns, and save them in a file.',[A('type','print(miner.getPatternsAsDataFrame())\n','I print'),A('type','miner.save("patterns.txt")','and save')]),
      ('Now I run the program, and here is the result. Bread is in four receipts. Bread and butter are together in three.',[A('term',330),A('clear'),C('python first.py','I run'),O('Frequent patterns were generated successfully using frequentPatternGrowth algorithm\n'+(T/'first.txt').read_text().rstrip('\n'),wait=1)]),
      ('To use your own file, give its name instead of the data, and the sign between the items.',[A('term',0),A('open','yourData.py',kind='py'),A('type','from PAMI.frequentPattern.basic.FPGrowth import FPGrowth\n\nminer = FPGrowth("purchases.csv", minSup=0.3, sep=",")\nminer.mine()\n','To use')]),
      ('A whole number is a count, and a decimal number is a share of the data. Begin high, and lower the value step by step. A very low value can give millions of patterns.',[A('type','\n# minSup=3    in 3 transactions\n','A whole'),A('type','# minSup=0.3  in 30 % of them\n','and a decimal'),A('type','# Begin high, then lower it step by step\n','Begin high')])]),
    ('06_prepareData','Prepare your data','unix',[
      ('In a text file, each line is one transaction. Its items are separated by a tab, or by another sign, such as a comma.',[A('open','shop.csv'),A('type','bread,milk,butter\n','each line'),A('type','bread,milk\nmilk,cereal\n','Its items')]),
      ('For patterns over time, the time comes first. It is a whole number that starts at one, not a date.',[A('open','overTime.csv'),A('type','1,bread,milk\n','the time'),A('type','2,bread\n4,bread,milk\n','It is a')]),
      ('For utilities, such as profits, I write the items, a colon, the total, another colon, and the value of each item.',[A('open','profits.csv'),A('type','bread,milk','the items'),A('type',':','a colon'),A('type','5','the total'),A('type',':','another'),A('type','2,3\nbread,jam:7:2,5\n','and the value')]),
      ('There are four rules. An item occurs only once in a line. Empty lines are skipped. Times are whole numbers. And values stand in the same order as the items.',[*head('Four rules'),N('An item occurs once in a line','An item'),N('Empty lines are skipped, with a warning','Empty'),N('Times are whole numbers from 1','Times are'),N('Values follow the order of the items','And values')]),
      ('You have an ordinary table with a header? Add it in the browser. PAMI shows you how it would turn the table into a database, and you decide.',[A('type','\n# An ordinary table\n\n','You have'),N('Add it in the browser: python -m PAMI.gui','Add it'),N('Look at the proposed steps, and approve them','PAMI shows')])]),
    ('07_choosePattern','Which pattern do I need?','unix',[
      ('Do not start with an algorithm. Start with your question.',[picture('images/pamiQuestions.jpg','questions.jpg'),A('point',[500,300]),A('point',[700,420],'Start with')]),
      ('What occurs together often? Use frequent patterns. If common items disturb you, use correlated patterns. If you want fewer results, use closed or maximal patterns.',[*head('What occurs together?'),N('Often together:   FPGrowth','Use frequent'),N('Belong together:  CoMine','use correlated'),N('Fewer results:    CHARM, MaxFPGrowth','use closed')]),
      ('What returns regularly? Use periodic-frequent patterns. What occurs in neighbouring places? Use geo-referenced patterns. What follows what? Use sequential patterns.',[A('type','\n# When, and where?\n\n','What returns'),N('Regularly:         PFPGrowth','Use periodic'),N('In nearby places:  SpatialECLAT','Use geo'),N('In an order:       PrefixSpan','Use sequential')]),
      ('What earns the most? Use high-utility patterns. Which structures occur in many graphs? Use frequent subgraphs.',[A('type','\n# And more\n\n','What earns'),N('Most profit:       EFIM','Use high'),N('In graphs:         GSpan','Use frequent')]),
      ('If you are not sure, ask in the chat. Describe what you want to know, and it proposes a kind of pattern, with its reasons.',[A('term',200),A('clear'),C('python -m PAMI.chat purchases.csv','ask in')])]),
    ('08_browser','PAMI in the browser','unix',[
      ('I start PAMI in my browser with one command. Everything stays on my computer. At the first start, I read the terms, and accept them.',[*FULL,A('clear'),C('python -m PAMI.gui','I start'),A('web',G+first['start']['shot'],'Everything')]),
      ('I click Add file, and choose my file. It appears above the message box, with the kind of data that PAMI has recognised.',hit('add','click Add file')+[A('wait',.6),A('point',[first['add']['at'][0],first['add']['at'][1]-60],'It appears',web=True)]),
      ('If the kind is wrong, I click the file and change it.',[]),
      ('Now I click Run an algorithm. I choose the patterns, and then the algorithm.',hit('open','Run an')+hit('family','choose the patterns')+hit('algorithm','and then')),
      ('I type the value, and click Run.',keys+hit('run','click Run')),
      ('The patterns appear, together with a check of the result. I can search them, sort them, and save them for Excel.',[A('shot',G+first['result']['shot'],'The patterns'),A('point',[420,250],'together'),A('shot',G+first['table']['shot'],'I can search'),A('point',[760,430],'sort them')]),
      ('With a language model, I can also ask in my own words. The next video shows how to get one, for free.',[A('point',[1010,640],'a language')])]),
    ('09_languageModel','Get a language model','unix',[
      ('A language model reads your question, and explains the result. It computes no patterns, and all algorithms also work without it.',[*head('What a language model does'),N('It reads your question, and explains the result','reads your'),N('It computes no patterns','It computes'),N('PAMI works without it, too','and all')]),
      ('First, I look for models that are already on my computer. This command installs nothing.',[*FULL,A('clear'),C('python -m PAMI.assistant.find','I look'),O(find,wait=1.2)]),
      ('This computer has none. So I start the setup. It leads me to a free model, step by step.',[C('python -m PAMI.assistant.setup','So I start'),A('out',setup,wait=1.2)]),
      ('I choose number one. It shows the name, the licence and the size, and it asks before it downloads anything. A small model needs at least four gigabytes of free memory.',[C('1','I choose')]),
      ('You can also use a service, such as Claude, with your own account. The provider may charge you.',[A('clear'),C('pip install -q "pami[agent]"','You can'),O()]),
      ('And your data? The model never sees the rows of your data. Before anything is sent to another computer, PAMI asks you. And a model can be wrong, so compare its words with the patterns.',[A('term',0),A('open','notes.md',kind='md'),A('type','\n# Your data\n\n','And your'),N('No rows of your data are sent','The model'),N('PAMI asks before it sends anything','Before'),N('Compare the words with the patterns','so compare')])]),
    ('10_agent','The agent and the terminal chat','unix',[
      ('The agent plans the work for me. I give it a file, and the kind of pattern. I give no threshold here, so it proposes one from trial runs on my data.',[*FULL,A('clear'),C('python -m PAMI.agent --database database.txt --family frequentPattern','I give it')]),
      ('This is its plan. I read it, because nothing runs on my full data before I agree. Then I say yes.',[A('out','\n'+wrap(agent[0][1].strip('\n')).rstrip()+' ',wait=.4),C('y','Then I say')]),
      ('Afterwards, it checks the result. Here, the certificate says that nothing is wrong, and nothing is missing. It can prove this for 34 of the 47 families.',[A('out',agent[2][1].rstrip('\n')+'\n'+PROMPT)]),
      ('There is also a chat. I can ask in my own words, or use commands. Run starts an algorithm of my choice.',[A('clear'),C('python -m PAMI.chat database.txt','There is'),A('out',P(0)+' '),C(chat[1][1],'Run starts'),A('out',P(2)+' ')]),
      ('I say yes, and here are the patterns.',[C('y','yes'),A('out',run+' ',wait=.6)]),
      ('Save writes them into a file, which Excel can also open. And help lists all other commands.',[C('/save R1 patterns.csv','Save'),A('out',re.sub(r'/tmp/\S*/patterns','patterns',P(6))+' ',wait=.6),C('/help','And help')])]),
    ]
    return [dict(key='general/'+k,file='general/'+k,name=k,title=t,family='general',prompt=p,steps=[dict(say='Hello, and welcome to PAMI. '+(t if t.endswith('?') else t+'.'),do=[A('title',[t,'PAMI tutorial'])])]+[dict(say=x,do=a) for x,a in S+[END]]) for k,t,p,S in L]
