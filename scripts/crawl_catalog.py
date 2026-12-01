import re, json, time, sys, urllib.request, ssl, os
BASE="https://debates.parlamento.pt"
def get(url, tries=6):
    for t in range(tries):
        try:
            req=urllib.request.Request(BASE+url, headers={"User-Agent":"Mozilla/5.0 (research; DH corpus study)"})
            with urllib.request.urlopen(req, timeout=60) as r:
                h=r.read().decode('utf-8','replace')
            if 'Verificação do navegador' in h:
                raise Exception('challenge')
            return h
        except Exception as e:
            wait=3*(t+1); print('retry',url,e,wait,file=sys.stderr); time.sleep(wait)
    raise Exception('fail '+url)

out=[]
for leg in range(1,12):
    L=f"{leg:02d}"
    h=get(f"/catalogo/r2/dan/01/{L}")
    sess=sorted(set(re.findall(rf'/catalogo/r2/dan/01/{L}/(\d\d)"',h)))
    for s in sess:
        hs=get(f"/catalogo/r2/dan/01/{L}/{s}")
        rows=re.findall(r'<a href="(/catalogo/r2/dan/01/'+L+'/'+s+r'/([0-9A-Za-z]+)/(\d{4}-\d\d-\d\d))">[^<]*</a>\s*</td>\s*<td>(.*?)</td>\s*<td>\s*(\d+)\s*</td>',hs,re.S)
        links=set(re.findall(r'/catalogo/r2/dan/01/'+L+'/'+s+r'/[0-9A-Za-z]+/\d{4}-\d\d-\d\d"',hs))
        for url,num,date,mid,pages in rows:
            out.append(dict(leg=leg,sess=s,num=num,date=date,pages=int(pages),url=url))
        print(L,s,len(rows),len(links),file=sys.stderr)
        time.sleep(0.5)
OUTF=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','data','catalog','catalog.json')
json.dump(out,open(OUTF,'w'),ensure_ascii=False,indent=0)
print(len(out), sum(x['pages'] for x in out))
