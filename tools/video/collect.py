"""For every algorithm: the arguments of its documented example as files, the printed result, and the methods it has. usage: collect.py part parts"""
import sys, os, ast, doctest, io, json, contextlib, tempfile, pathlib, re, inspect, importlib
from _paths import R,T,V
import notebooks as n, pandas as pd
part,parts=int(sys.argv[1]),int(sys.argv[2]); out=V/'data'; out.mkdir(exist_ok=True)
for k,e in enumerate(n.algorithmEntries()):
    if k%parts!=part: continue
    I=(T/'ideas.txt').read_text(); start=f"{e.family}/{e.variant or '-'}/"; key=start+e.path.stem; key=key if key+'|' in I else start+e.module.split('.')[-1]; d=out/key.replace("/","__"); d.mkdir(exist_ok=True); os.chdir(d); row=dict(key=key,name=e.path.stem,cls=e.cls,module=e.module,family=e.family,variant=e.variant,needs=e.needs,summary=e.summary)
    ns={}; node=n._call(e)[0]; text=[]
    for ex in doctest.DocTestParser().get_examples(e.doc):
        src=ex.source
        if '+SKIP' in src and 'save' in src: continue
        try:
            with contextlib.redirect_stdout(io.StringIO()): exec(compile(src,'x','exec'),ns)
        except BaseException as x: row.setdefault('skipped',[]).append(f"{src.strip()[:80]} -> {type(x).__name__}: {str(x)[:80]}")
        text.append((src,ex.want))
    row['example']=text; A=[]
    for a in list(node.args)+node.keywords:
        name=None
        if isinstance(a,ast.keyword): name,a=a.arg,a.value
        try: v=eval(compile(ast.Expression(ast.fix_missing_locations(a)),'x','eval'),ns)
        except Exception as x: A.append((name,ast.unparse(a),'ERROR '+str(x))); continue
        if isinstance(v,pd.DataFrame): A.append((name,ast.unparse(a),{'columns':list(map(str,v.columns)),'head':v.head(2).to_dict('list'),'rows':len(v)})); v.to_pickle(f'arg_{ast.unparse(a)}.pkl')
        else: A.append((name,ast.unparse(a),repr(v)))
    row['args']=A; row['files']=sorted(p.name for p in d.iterdir())
    c=ns.get(e.cls)
    if c: row['methods']=[m for m in ('mine','save','getPatterns','getPatternsAsDataFrame','printResults') if hasattr(c,m)]; row['mineSignature']=str(inspect.signature(c.mine)); row['signature']=str(inspect.signature(c.__init__))
    (d/'row.json').write_text(json.dumps(row,default=str,indent=1))
print('done',part)
