"""The words of the lessons: families.txt, ideas.txt, the parameters, and how the name of an algorithm is spoken."""
import json,glob,ast,re,sys,os,pathlib
from _paths import R,T,V
import notebooks as n
from PAMI.agent._registry import registry
reg={e['id']:e for e in registry().values()}
F={l.split('|')[0]:l.rstrip('\n').split('|')[1:] for l in open(T/'families.txt')}; I=dict(l.rstrip('\n').split('|',1) for l in open(T/'ideas.txt'))
SAY=dict(minSup='the minimum support',maxPer='the maximum period',minPS='the minimum periodic support',minUtil='the minimum utility',nFile='a file of neighbours',k='the number of patterns that you want',minAllConf='the minimum all-confidence',
 itemSup='the minimum support of each item',minLength='the minimum length',faultTolerance='the number of items that may be missing',MIS='a file with the minimum support of every item',minRS='the minimum relative support',minRF='the minimum relative frequency',
 minCS='the minimum coverage support',maxOR='the maximum overlap ratio',wFile='a file of weights',minWeight='the minimum weight',relativePS='the relative periodic support',minPR='the minimum periodic ratio',maxSoPer='the tolerated delay',minDur='the minimum duration',
 minRec='the minimum number of intervals',maxLa='the maximum lability',maxPerAllConf='the maximum periodic all-confidence',minWS='the minimum weighted support',minUR='the minimum utility ratio',ratio='the minimum utility ratio',windowSize='the size of the window',paneSize='the size of a pane',
 maxIAT='the maximum time between two occurrences',expSup='the minimum expected support',expWSup='the minimum weighted expected support',maxLength='the maximum length',maxGap='the maximum gap',X='the margin for the supports of the items',epsilon='the accepted error',minGTC='the minimum graph coverage',minGTPC='the minimum coverage of a pattern',
 minConf='the minimum confidence',minLev='the minimum leverage',minLift='the minimum lift',dbLen='the number of transactions',outputFile='the name of the result file',oFile='the name of the result file',threads='the number of threads',numWorkers='the number of workers',outFile='the name of the result file')
FILE=dict(nFile='neighbours.txt',wFile='weights.txt',MIS='minimumSupports.txt')
def join(x): return x[0] if len(x)==1 else ', '.join(x[:-1])+' and '+x[-1]
def spoken(name):
    s=name.replace('_',' ')
    special={'FPGrowth':'F P growth','PPP_ECLAT':'three P ECLAT','PPPGrowth':'three P growth','GThreePGrowth':'G three P growth','GSpan':'g Span','EFIM':'E FIM','CMine':'C Mine','CPPG':'C P P G','GSP':'G S P','TKG':'T K G','FAE':'F A E','Aprioribitset':'Apriori bitset','ECLATbitset':'ECLAT bitset','GFSPminer':'G F S P miner','GPFgrowth':'G P F growth','MMSBprefixSpan':'M M S B prefix span','parallel3PGrowth':'parallel three P growth',
     'Max3PGrowth':'Max three P growth','k3PMiner':'K three P Miner','F3PMiner':'F three P Miner','cuF3PMiner':'cu F three P Miner','cpucuGPPMiner':'C P U cu G P P Miner','gdscuGPPMiner':'G D S cu G P P Miner','HDSHUIM':'H D S H U I M',
     'TKSHUIM':'T K S H U I M','MSECLAT':'M S ECLAT','FTECLAT':'F T ECLAT','PFECLAT':'P F ECLAT','GPUEFIM':'G P U E FIM','PGeoBitGrowth1':'P Geo Bit growth one','STEclat':'S T ECLAT','UVEclat':'U V ECLAT','SPPEclat':'S P P ECLAT','cuEclat':'cu ECLAT','cuEclatBit':'cu ECLAT Bit','cudaEclatGCT':'cuda ECLAT G C T','confidence':'the confidence program','lift':'the lift program','leverage':'the leverage program'}
    if name in special: return special[name]
    s=re.sub(r'^cu(da)?(?=[A-Z])',lambda m:'cuda ' if m[1] else 'cu ',s); s=re.sub(r'(?<=[a-z])(?=[A-Z])',' ',s); s=re.sub(r'(?<=[A-Z])(?=[A-Z][a-z])',' ',s)
    out=[]
    for w in s.split():
        out.append(' '.join(w) if w.isupper() and len(w)<=6 and w not in('ECLAT','CHARM','SPADE','SPAM','TSPIN','MUSE') else w)
    return re.sub(r'\bPlus\b','plus',' '.join(out)).replace('Growth','growth')
