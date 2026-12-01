import json, os, sys, time, urllib.request, urllib.parse, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
BASE="https://debates.parlamento.pt"
BASE=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..")
OUT=os.path.join(BASE,"work","raw"); os.makedirs(OUT,exist_ok=True)
cat=json.load(open(os.path.join(BASE,'data','catalog','catalog.json')))
lock=threading.Lock(); stats={'ok':0,'fail':0,'skip':0}
def fname(x): return f"{OUT}/{x['leg']:02d}_{x['sess']}_{x['num']}_{x['date']}.txt"
def fetch(x):
    fn=fname(x)
    if os.path.exists(fn) and os.path.getsize(fn)>200:
        with lock: stats['skip']+=1
        return
    data=urllib.parse.urlencode(dict(exportType='txt',exportControl='documentoCompleto',paginaInicial=1,paginaFinal=x['pages'],
        periodo='r2',publicacao='dan',serie='01',legis=f"{x['leg']:02d}",sessao=x['sess'],numero=x['num'],data=x['date'],pagina=1,exportar='Exportar')).encode()
    for t in range(8):
        try:
            req=urllib.request.Request(BASE+"/pagina/export",data=data,headers={"User-Agent":"Mozilla/5.0 (research; DH corpus study)","Content-Type":"application/x-www-form-urlencoded"})
            with urllib.request.urlopen(req,timeout=180) as r:
                ct=r.headers.get('Content-Type',''); b=r.read()
            txt=b.decode('utf-8','replace')
            if 'text/plain' not in ct or 'Verificação do navegador' in txt[:5000]:
                raise Exception('bad response '+ct)
            open(fn,'w',encoding='utf-8').write(txt)
            with lock: stats['ok']+=1
            time.sleep(0.3)
            return
        except Exception as e:
            time.sleep(min(60,4*(t+1)))
            last=e
    with lock: stats['fail']+=1
    print('FAIL',x['url'],last,file=sys.stderr,flush=True)
t0=time.time()
with ThreadPoolExecutor(max_workers=int(sys.argv[1]) if len(sys.argv)>1 else 3) as ex:
    futs=[ex.submit(fetch,x) for x in cat]
    for i,f in enumerate(as_completed(futs)):
        if i%100==0: print(i,stats,round(time.time()-t0),'s',flush=True)
print('DONE',stats,round(time.time()-t0),'s',flush=True)
