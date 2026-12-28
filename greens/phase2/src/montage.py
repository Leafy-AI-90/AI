from mine import *
lookup={r['id']:r for file in Path('annotations').glob('[A-F].json') for r in json.loads(file.read_text(encoding='utf-8-sig')) if r['leaves']}
for prefix in ['I105','W104384','W719','W978','I469','I173','I349']:
    keys=sorted(k for k in lookup if k.startswith(prefix))
    grid=Image.new('RGB',(888,233*((len(keys)+2)//3)),'white')
    for n,k in enumerate(keys):
        im=Image.open('queue/'+k+'.jpg').convert('RGB')
        d=ImageDraw.Draw(im)
        for j,l in enumerate(lookup[k]['leaves']):
            pts=list(map(tuple,l['xy']))
            d.line(pts+pts[:1],fill=['yellow','cyan','magenta'][j],width=3)
        im=ImageOps.contain(im,(294,210))
        grid.paste(im,(n%3*296,233*(n//3)))
        ImageDraw.Draw(grid).text((n%3*296,233*(n//3)+211),k,fill='black')
    grid.save(BASE/(prefix+'.jpg'),quality=92)
