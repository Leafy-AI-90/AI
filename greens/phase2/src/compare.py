from mine import *
lookup={r['id']:r for file in Path('annotations').glob('[A-F].json') for r in json.loads(file.read_text(encoding='utf-8-sig'))}
pairs=list(csv.DictReader(open(BASE/'leaf_matches.csv')))
grid=Image.new('RGB',(720,228*len(pairs)),'white')
for n,p in enumerate(pairs):
    for idx,name in enumerate(['left','right']):
        k,num=p[name].split('_')
        leaf=lookup[k]['leaves'][int(num)-1]
        im=Image.open('queue/'+k+'.jpg').convert('RGB')
        pts=list(map(tuple,leaf['xy']))
        ImageDraw.Draw(im).line(pts+pts[:1],fill='yellow',width=1)
        a,b=zip(*pts)
        box=(max(0,min(a)-36),max(0,min(b)-36),min(im.width,max(a)+36),min(im.height,max(b)+36))
        im=ImageOps.contain(im.crop(box),(358,209))
        grid.paste(im,(idx*360,228*n))
        ImageDraw.Draw(grid).text((idx*360,228*n+210),p[name],fill='black')
grid.save(BASE/'compare.jpg',quality=93)
