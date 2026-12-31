"""Records what a user sees in PAMI.gui, step by step, for every algorithm that the browser offers: the picture after every step, and where the mouse is.
usage: browser.py part parts [name,name]   (after runs.py, whose files it uses)"""
import sys,os,json,glob,pathlib,re,shutil,tempfile,threading
from _paths import R,T,V
os.environ['PAMI_CACHE']=tempfile.mkdtemp()
from playwright.sync_api import sync_playwright
from PAMI.gui._server import Server
from runs import FILE,KINDS
REMOTE=os.environ.get('PAMI_GUI_URL')                    # PAMI on a computer with an NVIDIA card, for the GPU algorithms
part,parts=int(sys.argv[1]),int(sys.argv[2]); only=sys.argv[3].split(',') if len(sys.argv)>3 else None; out=V/'gui'; out.mkdir(exist_ok=True)
server=None if REMOTE else Server(); REMOTE or threading.Thread(target=server.serve_forever,daemon=True).start(); ONE='#chats>*:nth-child(n+2){display:none!important}'
with sync_playwright() as p:
    b=p.chromium.launch(channel='chrome'); t=b.new_context(bypass_csp=True,viewport={'width':1104,'height':580},device_scale_factor=1.11957).new_page(); t.set_default_timeout(20000); t.goto(REMOTE or server.url); t.click('text=I accept'); t.add_style_tag(content=ONE)
    for k,f in enumerate(sorted(glob.glob(str(V/'runs/*/run.json')))):
        m=json.load(open(f)); d=pathlib.Path(f).parent; o=out/d.name
        if k%parts!=part or (m['backend']=='cuda')!=bool(REMOTE) or (only and m['name'] not in only): continue
        shutil.rmtree(o,ignore_errors=True); o.mkdir(); res=dict(name=m['name'],status='?'); steps=[]
        def shot(name): n=f'{len(steps):02}-{name}.jpg'; t.screenshot(path=str(o/n),type='jpeg',quality=88); return n
        def step(name,part=None,do=None,then=None):
            """The mouse goes to a part of the page, something is done there, and a picture is taken."""
            at=None
            if part is not None: part.scroll_into_view_if_needed(); z=part.bounding_box(); at=[round(z['x']+min(z['width']/2,150)),round(z['y']+z['height']/2)]
            if do: do()
            if then: then()
            t.wait_for_timeout(120); steps.append(dict(do=name,at=at,shot=shot(name)))
        try:
            val=m['values']; order=['iFile']+[x for x in val if x in FILE]; ids={}
            t.click('#newChat'); t.wait_for_timeout(300); step('start')
            for j,x in enumerate(order,1): step('add',t.locator('#attach'),lambda:t.set_input_files('#file',str(d/val[x])),lambda:t.wait_for_function(f"document.querySelectorAll('#datasets button').length>={j}")); ids[x]=f'D{j}'
            chip=t.locator('#datasets button').first; chip.click(); g=t.locator('dialog'); q=g.locator('select').first; q.wait_for(); have=q.input_value(); t.keyboard.press('Escape'); sep=m['sep']
            if (m['kind'] in KINDS and have!=m['kind']) or (sep and sep!='\t' and m['kind']!='graph'):
                step('kind',chip,chip.click,lambda:q.wait_for()); step('setKind',q,lambda:(q.select_option(m['kind']) if m['kind'] in KINDS else None,g.locator('input').first.fill(sep.replace('\t','\\t')) if sep else None)); z=g.get_by_text('Apply',exact=True); step('apply',z,z.click,lambda:t.wait_for_timeout(400)); res['kind']=m['kind']
            step('open',t.locator('#manual'),lambda:t.click('#manual'),lambda:g.locator('text=Algorithm').first.wait_for()); s=g.locator('select')
            step('family',s.nth(1),lambda:s.nth(1).select_option(m['family'])); step('algorithm',s.nth(2),lambda:s.nth(2).select_option(m['module']+'.'+m['cls']))
            for name,v in val.items():
                if name in('iFile','outFile','threads'): continue
                L=g.locator('label',has=t.locator('input')).filter(has_text=name); box=next(L.nth(i).locator('input') for i in range(L.count()) if L.nth(i).evaluate("e=>e.firstChild.textContent")==name); v=str(ids.get(name,v))
                for c in range(1,len(v)+1): step('value' if c==1 else 'key',box,(lambda:box.fill(v[:c])))
            go=g.locator('button.primary'); step('run',go,go.click,lambda:t.wait_for_timeout(150)); err=g.locator('p.error').inner_text() if g.is_visible() else ''
            if err: raise RuntimeError(err)
            t.wait_for_function("(c=>c&&!/Running|Checking the/.test(c.innerText)&&/\\d+ patterns? in|Run again/.test(c.innerText))([...document.querySelectorAll('.card')].at(-1))",timeout=90000); t.wait_for_timeout(400)
            c=t.locator('.card').last; res['text']=c.inner_text()[:1500]; n=re.search(r'(\d+) patterns? in',res['text'])
            if not n: raise RuntimeError('no result: '+res['text'][:200])
            c.evaluate("e=>e.scrollIntoView({block:'start'})"); step('result'); z=c.locator('table').first; z.count() and z.evaluate("e=>e.scrollIntoView({block:'end'})"); step('table',z if z.count() else None)
            res.update(status='ok',patterns=int(n[1]))
        except Exception as x:
            res['error']=f'{type(x).__name__}: {x}'[:300]
            try: t.keyboard.press('Escape'); t.reload(); t.wait_for_timeout(500); t.add_style_tag(content=ONE)
            except Exception: pass
        res['steps']=steps; (o/'steps.json').write_text(json.dumps(res)); print(res['name'],res['status'],res.get('patterns'),m.get('patterns'),res.get('error','')[:200].replace('\n',' '),flush=True)
    b.close()
server and server.shutdown()
