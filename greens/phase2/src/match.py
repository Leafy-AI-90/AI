"""Screen only already hand-labelled blades for shared local image features."""
from build import *
sys.path.insert(0,str(Path('../audit').resolve()))
import plant_pairs as pp
def run():
    pp.init()
    rows=[];features=[]
    for f in sorted(Path('annotations').glob('[A-F].json')):
        for p in json.loads(f.read_text(encoding='utf-8-sig')):
            im=Image.open('queue/'+p['id']+'.jpg').convert('RGB')
            # Preserve aspect ratio in a common canvas for the Phase 1 helper.
            canvas=Image.new('RGB',(812,812))
            canvas.paste(im)
            for j,l in enumerate(p['leaves'],1):
                mask=Image.new('L',canvas.size)
                ImageDraw.Draw(mask).polygon(list(map(tuple,l['xy'])),fill=1)
                pp.HEIGHT=812
                rows.append(dict(photo_id=p['id']+'_'+str(j),split='pending'))
                features.append(pp.features(canvas,mask))
    result=pp.screen(rows,features)
    with open(BASE/'leaf_matches.csv','w',newline='') as o:
        w=csv.DictWriter(o,fieldnames=pp.COLUMNS)
        w.writeheader();w.writerows(result)
    print(len(rows),'blades',len(result),'candidates')
    for r in result[:15]:print(r['left'],r['right'],r['inliers'],r['span_px'],r['scale'])
if __name__=='__main__':run()
