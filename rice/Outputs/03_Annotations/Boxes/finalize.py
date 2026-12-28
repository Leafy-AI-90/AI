"""Apply explicit visual decisions and verify all outputs. Paths relative to Boxes."""
from review import *
from segment import rotate
from scipy import ndimage as ndi
from collections import Counter

def savecsv(name,rows):
    with open(name,'w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def binary(path):
    im=Image.open(path)
    assert im.size==(384,384) and im.mode=='L'
    a=np.asarray(im)
    assert ((a==0)|(a==255)).all()
    return a>0

def main():
    for name in ('reviewed','ignore'):Path(name).mkdir(exist_ok=True)
    rows=json.loads(Path("candidates.json").read_text())
    picks=selected(rows)
    decisions={}
    for line in Path('decisions.txt').read_text(encoding='utf8').splitlines():
        if not line.strip() or line.startswith('#'):continue
        i,negative,poly,note=line.split('|')
        decisions['BD'+i.zfill(4)]=(negative,poly,note)
    assert set(decisions)=={r['id'] for r in picks}
    index={r['id']:j+1 for j,r in enumerate(picks)}
    tuples=list()
    atlas=Image.new('RGB',(6*264,8*150),'#16202a')
    draw=ImageDraw.Draw(atlas)
    thumbs=[]
    all_ignore='ignore_all.png'
    assert binary(all_ignore).all()
    for r,(src,im,boxes,blob) in zip(rows,read(),strict=True):
        ident=r['id']
        assert ident==src['id'] and r['compact_sha256']==sha('photos/'+ident+'.jpg')
        p='pseudo/'+ident+'.png'
        auto=binary(p)
        assert int(auto.sum())==r['pixels']
        for b in boxes:
            x,y,X,Y=rotate(b,r['angle_cw']//90)
            assert not auto[y:Y,x:X].all()
        bg,poly,note=decisions.get(ident,('','','No detailed visual decision. Ignore all pixels.'))
        status='candidate_hold' if r['pixels'] else 'no_candidate_hold'
        if r['duplicate_of']:status='duplicate_hold'
        elif ident in decisions:status='reviewed_hold'
        row=dict(id=ident,photo='photos/'+ident+'.jpg',mask=p,ignore_mask=all_ignore,quality=status,
                 provenance='pseudo-label',scope='none',positive_pixels=0,negative_pixels=0,
                 source=src['file'],part=src['part'],parent_id=ident,source_index=serial(r),
                 original_sha256=r['original_sha256'],compact_sha256=r['compact_sha256'],
                 duplicate_of=r['duplicate_of'],source_flag=r['flag'],exif_orientation=r['orientation'],
                 boxes=r['boxes'],box_file=r['box_file'],box_rotation_cw=r['angle_cw'],ambiguous=r['ambiguous'],
                 scores_0_90_180_270=' '.join(map(str,r['orientation_scores'])),pseudo_mask=p,
                 pseudo_pixels=r['pixels'],candidate_box_lines=' '.join(map(str,r['hits'])),
                 review_sheet=r['sheet'],zoom='',review_box_line='',crop_xy='',polygon_xy_local=poly,
                 background_xyxy_local=bg,note=note,split='unassigned',license='CC BY 4.0',
                 dataset='10.17632/86s4jzj2m4.3')
        if ident in decisions:
            j=index[ident]-1
            q,num,cx,cy,w,h=r['best']
            x,y=cx-32,cy-32
            row.update(zoom=f'zoom{j//8+1}.png',review_box_line=num,crop_xy=f'{x} {y}')
            region=(x,y,x+64,y+64)
            raw=im.crop(region)
            mark=raw.copy()
            if poly:
                assert not r['duplicate_of'] and not r['ambiguous'] and not r['flag']
                local=Image.new('L',(64,64))
                coords=list(map(int,poly.split()))
                assert 0<=min(coords) and max(coords)<64 and len(coords)%2==0
                ImageDraw.Draw(local).polygon(coords,fill=255)
                # Withhold the uncertain one-pixel perimeter. No implicit negatives.
                core=ndi.binary_erosion(np.asarray(local)>0,structure=np.ones((3,3)))
                nx,ny,X,Y=map(int,bg.split())
                neg=np.zeros_like(core)
                neg[ny:Y,nx:X]=True
                assert not (neg&ndi.binary_dilation(np.asarray(local)>0,iterations=2)).any()
                assert core.sum()>=20 and neg.sum()>=40 and not (neg&core).any()
                m='reviewed/'+ident+'.png'
                ignore='ignore/'+ident+'.png'
                for filename,arr,base in ((m,core,0),(ignore,~(core|neg),255)):
                    full=Image.new('L',(384,384),base)
                    full.paste(Image.fromarray(arr.astype('uint8')*255),(x,y))
                    full.save(filename)
                positive=binary(m)
                invalid=binary(ignore)
                assert not (positive&invalid).any()
                assert positive.sum()==core.sum() and ((~positive)&~invalid).sum()==neg.sum()
                assert (positive&auto).sum()>.4*core.sum()
                assert not np.array_equal(positive,auto)
                row.update(mask=m,ignore_mask=ignore,quality='reviewed_partial',provenance='AI_visual_manual_redraw',
                           scope='single_visible_mark_core_and_local_background',positive_pixels=int(core.sum()),
                           negative_pixels=int(neg.sum()))
                a=np.array(raw)
                for sel,color in [(core,[255,0,120]),(neg,[0,220,255])]:
                    a[sel]=a[sel]*.4+np.array(color)*.6
                mark=Image.fromarray(a)
                thumbs.append((ident,np.asarray(im.resize((24,24)),dtype=np.float32)))
            u,v=j%6*264,j//6*150
            atlas.paste(raw.resize((128,128),Image.Resampling.NEAREST),(u,v))
            atlas.paste(mark.resize((128,128),Image.Resampling.NEAREST),(u+130,v))
            draw.text((u,v+130),ident+(' partial' if poly else ' HOLD'),font=FONT,fill='white')
        row.update(mask_sha256=sha(row['mask']),ignore_sha256=sha(row['ignore_mask']))
        tuples.append(row)
    ready=[row for row in tuples if row['quality']=='reviewed_partial']
    for k in ('original_sha256','compact_sha256','id'):
        assert len({r[k] for r in ready})==len(ready)
    stack=np.stack([a for _,a in thumbs])
    stack-=stack.mean((1,2),keepdims=True)
    stack/=np.maximum(1e-8,np.linalg.norm(stack.reshape(len(stack),-1),axis=1)[:,None,None,None])
    corr=np.maximum.reduce([np.rot90(s,k,(1,2)).reshape(len(stack),-1)@stack.reshape(len(stack),-1).T
                            for s in (stack,stack[:,::-1]) for k in range(4)])
    np.fill_diagonal(corr,-1)
    a,b=np.unravel_index(corr.argmax(),corr.shape)
    report=dict(photos=len(rows),boxes=sum(int(r['boxes']) for r in rows),
        candidate_photos=sum(bool(r['pixels']) for r in rows),box_hits=sum(len(r['hits']) for r in rows),
        orientation=Counter(str(r['angle_cw'])+(' uncertain' if r['ambiguous'] else ' tentative') for r in rows),
        quality=Counter(r['quality'] for r in tuples),reviewed=len(picks),ready=len(ready),
        positives=sum(r['positive_pixels'] for r in ready),negatives=sum(r['negative_pixels'] for r in ready),
        max_reviewed_correlation=float(corr[a,b]),pair=[thumbs[a][0],thumbs[b][0]],
        unique=len({r['compact_sha256'] for r in rows}))
    print(report)
    atlas.save('reviewed.png')
    savecsv('manifest.csv',tuples)
    savecsv('ready_partial.csv',ready)
    Path('checks.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
