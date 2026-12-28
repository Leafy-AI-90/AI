"""Render numerically computed inputs at matching fields of view, plus the actual model predictions."""
from features import *
from data import *
from PIL import ImageDraw,ImageFont
root=Path(__file__).resolve().parents[1]
o=root.parent;fig=root/'Figures'
def font(size,bold=False):return ImageFont.truetype('arialbd.ttf' if bold else 'arial.ttf',size)
def col(c):return Image.fromarray(np.rint(np.clip(c,0,1)*255).astype('uint8')).convert('RGB')
def chroma(a,b):
    y=(65+16)/116
    f=np.stack((a/500+y,np.full_like(a,y),y-b/200),axis=2)
    xyz=np.where(f>6/29,f**3,3*(6/29)**2*(f-4/29))*[.95047,1.,1.08883]
    rgb=xyz@np.array([[3.2404542,-1.5371385,-.4985314],[-.969266,1.8760108,.041556],[.0556434,-.2040259,1.0572252]]).T
    return col(np.where(rgb<=.0031308,12.92*rgb,1.055*np.maximum(0,rgb)**(1/2.4)-.055))
def plates(im):
    x=resize(im,512);c,d,a,b,f=derive(x)
    # Brightness scaling held constant for every row. The two G maps remain separate in the model.
    return [Image.fromarray(resize(im,256)),Image.fromarray(x),col(c),col(d/.21),chroma(a,b),col(f/.45),col(np.stack((f/.45,d/.21,.16*f/.45+d/.21),axis=2))]
def center(mask,span):
    a=np.asarray(mask.resize((512,512),Image.Resampling.NEAREST))>127
    found=nd.uniform_filter(a.astype('float32'),span,mode='constant')
    y,x=np.unravel_index(found.argmax(),found.shape)
    return (int(x),int(y))
def box(x,y,n):
    l=int(np.clip(x-n//2,0,512-n));t=int(np.clip(y-n//2,0,512-n))
    return (l,t,l+n,t+n)
def crop(im,roi,side):
    s=im.width/512
    return im.crop(tuple(round(k*s) for k in roi)).resize((side,side),Image.Resampling.BICUBIC)
def gallery(rows,fname,title,cap=210):
    pitch=cap+9;left=154;wid=left+7*pitch+14;pad=124
    sheet=Image.new('RGB',(wid,pad+len(rows)*pitch+83),'#101d2a')
    dr=ImageDraw.Draw(sheet)
    def text(x,y,v,sz=16,colour='#e9f0f5',bold=False):dr.text((x,y),v,font=font(sz,bold),fill=colour)
    text(18,12,title,26,bold=True)
    text(18,49,'Same crop across each row. B through G use 512 px RGB. C through G also receive the feature maps shown here.',16,'#b7cbd9')
    for i,(a,b) in enumerate([('A   RGB','256 px'),('B   RGB','512 px'),('C   CLAHE','Local brightness'),('D   Scharr','Edges'),('E   Lab','Colour only'),('F   Black-hat','Dark detail'),('G   D + F','Both channels')]):
        text(left+i*pitch,76,a,18,'#8ce4d8',True);text(left+i*pitch,98,b,15)
    for j,(name,kind,im,roi) in enumerate(rows):
        y=pad+j*pitch
        text(15,y+cap//2-22,name,16,bold=True);text(15,y+cap//2,kind,14,'#b7cbd9')
        for i,img in enumerate(plates(im)):sheet.paste(crop(img,roi,cap),(left+i*pitch,y))
    y=pad+len(rows)*pitch
    text(18,y+10,'D and F use the same brightness scale within each column. E shows a* and b* at a constant lightness. G shows edges in cyan and dark detail in red.',16)
    text(18,y+38,'These are input measurements. Bright responses can occur on veins, shadows and leaf edges as well as on spots.',16,'#b7cbd9')
    sheet.save(fig/fname)
def make():
    d=ds();rr=[r for r in d.rows if r['role'] in ('primary','external','challenge')]
    samples=[];source=[]
    for key,short,sz in [('Blast/BLAST2_031.JPG','RiceSeg 031',208),('PS77','PlantSeg 77',172),('PS78','PlantSeg 78',148)]:
        x,m=d.pair(next(r for r in rr if r['id']==key))
        samples.append((short,'Blast label',x,box(*center(m,sz//2),sz)))
    x=Image.open(o/'02_Sources/JournalData/Rifat/Healthy/HL_5.jpg')
    x.draft('RGB',(480,480));x=x.convert('RGB')
    a=resize(x,512);a1=derive(a)[4];a1[np.mean(a,axis=2)>210]=0
    y,x0=np.unravel_index(nd.uniform_filter(a1,48).argmax(),a1.shape)
    samples.append(('Healthy 005','Healthy label',x,box(x0,y,166)))
    for name,k,img,roi in samples:source.append(dict(name=name,label=k,roi512=roi))
    gallery(samples,'features.png','What the seven experiments see')
    gallery([(n,k,im,(0,0,512,512)) for n,k,im,r in samples],'full_frames.png','Full frames before the comparison crops')
    savecsv(fig/'crop_coordinates.csv',source)
if __name__=='__main__':make()
