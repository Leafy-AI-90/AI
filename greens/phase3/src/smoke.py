from tap import *
import csv,json,hashlib
from pathlib import Path
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def main():
    torch.set_num_threads(4)
    rows=list(csv.DictReader(open('data/manifest.csv',encoding='utf8')))
    p=Path('runs/full108')
    assert set((p/'fit.txt').read_text().splitlines())=={r['name'] for r in rows}
    assert len(rows)==108
    assert sha('data/review.json')==json.loads((p/'config.json').read_text())['export']
    enc=backbone();net=load_model(p/'decoder.safetensors')
    first,second=rows[:2]
    assert first['photo']==second['photo']
    im=ImageOps.exif_transpose(Image.open('../phase2/photos/'+first['photo']+'.jpg')).convert('RGB')
    masks=[]
    for r in [first,second]:
        x,y=[round((int(r[t])+.5)*a/int(r[k])-.5) for t,k,a in [('tx','width',im.width),('ty','height',im.height)]]
        mask=infer(enc,net,im,(x,y))
        assert mask.shape==(im.height,im.width) and mask[y,x] and mask.any() and not mask.all()
        masks.append(mask)
        print(r['name'],(x,y),im.size,int(mask.sum()))
    assert not np.array_equal(*masks)
    for run in [Path('runs/grouped96'),p]:
        print(run,sha(run/'decoder.safetensors'))
        assert len(list(csv.DictReader(open(run/'history.csv'))))==40
    print('Full-fit smoke test passed. Two separate taps produce different masks.')
if __name__=='__main__':main()
