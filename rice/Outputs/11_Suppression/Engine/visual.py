from generate import *
from PIL import ImageDraw
def show(source,method,filename):
    rr=[r for r in read(here/source) if r['group']=='screen']
    ids,a,b=get('screen')
    refs=read(outputs/'09_Reviewed/Benchmark/res512_screen.csv')
    flag=[r for r in read(outputs/'10_Round2/Benchmark/guard_control.csv') if r['group']=='screen']
    chosen=[j for j,r in enumerate(rr) if int(r[method]) and int(flag[j]['without_new'])]
    sheet=Image.new('RGB',(4*316,186*((len(chosen)+3)//4)),(8,14,20));draw=ImageDraw.Draw(sheet)
    for n,j in enumerate(chosen):
        r=refs[j]
        with Image.open(outputs/'02_Sources/JournalData'/r['path']) as im:
            im.draft('RGB',(480,480));o=im.convert('RGB').resize((512,512))
        mask=policy.masks(a[j],a[j],b[j],128,['guard'])['guard']
        yi,xi=np.where(mask)
        x=(n%4)*316;y=(n//4)*186
        l=max(0,xi.min()*4-20);t=max(0,yi.min()*4-20);u=min(512,xi.max()*4+24);v=min(512,yi.max()*4+24)
        crop=o.crop((l,t,u,v));crop.thumbnail((155,155))
        sheet.paste(crop,(x,y))
        import scipy.ndimage as ndi
        edge=mask^ndi.binary_erosion(mask)
        rgb=np.array(o);rgb[np.asarray(Image.fromarray(edge).resize((512,512),Image.Resampling.NEAREST))]=[0,255,252]
        crop=Image.fromarray(rgb).crop((l,t,u,v));crop.thumbnail((155,155));sheet.paste(crop,(x+156,y))
        draw.text((x,y+161),f"{r['source_label']} {ids[j]}  p={a[j].max():.3f} q={b[j].max():.3f}")
    sheet.save(here/filename)
if __name__=='__main__':show('vetoes.csv','rim_or_green','audit_rgb.jpg')
