from mine import *
rows=list(csv.DictReader(open(BASE/'downloads.csv',encoding='utf8')))
done={r['id'] for file in Path('annotations').glob('*.json') for r in json.loads(file.read_text(encoding='utf-8-sig'))}
left=[r for r in rows if r["sha"] and r['id'] not in done]
for i in range(0,len(left),64): sheet(left[i:i+64],BASE/f'screen{i}.jpg',8,114,86)
print('untraced',len(left))
