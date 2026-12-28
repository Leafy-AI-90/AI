"""Within Bangladesh previews only. Similarity flags do not establish plant IDs."""
from source import *
from finalize import savecsv
from collections import defaultdict
import json
def main():
    with open('manifest.csv',newline='',encoding='utf8') as f:rows=list(csv.DictReader(f))
    arr=np.stack([np.asarray(Image.open(r['photo']).convert('RGB').resize((24,24)),dtype=np.float32) for r in rows])
    arr-=arr.mean(axis=(1,2),keepdims=True)
    n=len(arr)
    arr/=np.maximum(1e-8,np.linalg.norm(arr.reshape(n,-1),axis=1)[:,None,None,None])
    norm=arr.reshape(n,-1)
    corr=np.zeros((n,n),dtype=np.float32)
    for var in (arr,arr[:,::-1]):
        for k in range(4):
            np.maximum(corr,np.rot90(var,k,(1,2)).reshape(n,-1)@norm.T,out=corr)
    assert np.isfinite(corr).all()
    np.fill_diagonal(corr,-1)
    links=[]
    parent=list(range(n))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    for i,j in zip(*np.where(np.triu(corr,1)>=.92)):
        a,b=root(i),root(j)
        parent[max(a,b)]=min(a,b)
        links.append(dict(first=rows[i]['id'],second=rows[j]['id'],correlation=round(float(corr[i,j]),6),
                          exact=int(rows[i]['compact_sha256']==rows[j]['compact_sha256'])))
    for i,r in enumerate(rows):
        r.update(similarity_group=rows[root(i)]['id'],nearest_preview=rows[corr[i].argmax()]['id'],
                 nearest_corr=round(float(corr[i].max()),6))
    ready=[r for r in rows if r['quality']=='reviewed_partial']
    print('flagged links',len(links),'groups',len(set(r['similarity_group'] for r in rows)),
          'ready groups',len(set(r['similarity_group'] for r in ready)),'ready with links',
          [(r['id'],r['nearest_preview'],r['nearest_corr']) for r in ready if r['nearest_corr']>=.92])
    savecsv('similarity.csv',links)
    savecsv('manifest.csv',rows)
    savecsv('ready_partial.csv',ready)
if __name__=='__main__':main()
