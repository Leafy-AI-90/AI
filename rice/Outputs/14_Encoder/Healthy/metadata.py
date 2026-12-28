from urllib.request import urlopen, Request
from pathlib import Path
import json,concurrent.futures
def fetch(t):
 n,u=t
 try:
  with urlopen(Request(u,headers={'User-Agent':'RiceLeafResearch/1.0','Accept':'application/json'}),timeout=25)as r:
   d=r.read();j=json.loads(d);Path(n+'.json').write_bytes(d)
   if n=='tree':
    p=[q for q in j['tree']if 'healthy_rice_leaf/images/'in q['path']];print(n,j['sha'],len(p),p[:1],p[-1:],flush=True)
   else:print(n,j.get('licenseName'),j.get('licenses'),j.get('subtitle'),j.get('totalBytes'),j.get('description','')[:200],flush=True)
 except Exception as e:print(n,str(e),flush=True)
with concurrent.futures.ThreadPoolExecutor(3)as w:list(w.map(fetch,[('tree','https://api.github.com/repos/ai-agriculture-circuits-and-systems/rice_leaf_disease_classification/git/trees/main?recursive=1'),('dataset','https://www.kaggle.com/api/v1/datasets/view/anshuhlm257/rice-disease-dataset')]))
