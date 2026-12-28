"""Pick a reproducible spread for close review. No automatic approval."""
from source import *
from segment import overlay
import json
def serial(r):return int(Path(r['file']).stem.split('_')[-1])
def selected(rows):
    pool=[r for r in rows if r['best'] and not r['flag'] and not r['duplicate_of'] and not r['ambiguous']
          and 14<=max(r['best'][4:])<=48 and min(r['best'][4:])>=8 and min(r['best'][2:4])>=32 and max(r['best'][2:4])<=352]
    pool.sort(key=lambda r:r['best'][0]*min(1,max(r['best'][4:])/26),reverse=True)
    picked=[]
    for sep in (15,8,4):
        for r in pool:
            if all(abs(serial(r)-serial(a))>=sep for a in picked):
                picked.append(r)
                if len(picked)==48:return picked
    return picked

def review(pick,final=False):
    for i,r in enumerate(pick):
        ident=r['id']
        im=Image.open('photos/'+ident+'.jpg').convert("RGB")
        key='reviewed' if final and Path('reviewed/'+ident+'.png').exists() else 'pseudo'
        mask=np.asarray(Image.open(key+'/'+ident+'.png'))>0
        q,j,x,y,w,h=r['best']
        box=(x-32,y-32,x+32,y+32)
        thumb=im.resize((190,190))
        ImageDraw.Draw(thumb).rectangle(tuple(round(v*190/384) for v in box),outline='cyan')
        if i%8==0:
            sheet=Image.new('RGB',(2*740,4*288),'#181d23')
            d=ImageDraw.Draw(sheet)
        u,v=i%2*740,(i%8//2)*288
        sheet.paste(thumb,(u,v+25))
        d.text((u,v+218),f"{i+1}  {ident}   #{serial(r)}",fill='white',font=FONT)
        d.text((u,v+237),f"box {j}  CW {r['angle_cw']}   {key}",fill='white',font=FONT)
        d.text((u,v+256),f"{x-32},{y-32} + local x,y",fill='white',font=FONT)
        for t,img in enumerate([im,overlay(im,mask)]):
            xx=u+212+t*266
            yy=v+15
            sheet.paste(img.crop(box).resize((256,256),Image.Resampling.NEAREST),(xx,yy))
            if t==0:
                for a in range(0,64,8):
                    d.text((xx+a*4,yy-1),str(a),fill='white',font=FONT,anchor='mb')
                    d.text((xx-2,yy+a*4),str(a),fill='white',font=FONT,anchor='rm')
                    for b in range(0,64,8):d.point((xx+a*4,yy+b*4),fill='cyan')
        if i%8==7 or i==len(pick)-1:
            sheet.save(('checked' if final else 'zoom')+str(1+i//8)+'.png')

if __name__=='__main__':
    rows=json.loads(Path('candidates.json').read_text())
    pick=selected(rows)
    print(len(pick),[r['id'] for r in pick])
    review(pick)
