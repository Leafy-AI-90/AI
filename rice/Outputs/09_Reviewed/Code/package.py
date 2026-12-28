from approve import *
import io,zipfile,ast
rv=root/'Review'
a=read(rv/'annotations.csv');assert len(a)==26
cards=(rv/'Review_round2.html').read_text(encoding='utf8')
old={r['id']:r for r in read(out/'04_Models/all95/additional.csv')}
co={r['id']:ast.literal_eval(r['crop_xy']) for r in read(out/'03_Annotations/Rifat/manifest.csv')}
qa=[]
with zipfile.ZipFile(root/'Leafy_round2.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
 for r in a:
  uid=r['id'];p=old[uid]
  for name in ['photo','original_mask','mask']:
   f=rv/r[name];assert f.is_file()
   assert sha(f)==(p['hash'] if name=='photo' else r['mask_sha256' if name=='mask' else 'old_sha256'])
   path=name+'/'+uid+f.suffix
   z.writestr(path,f.read_bytes());cards=cards.replace(r[name],path);r[name]=path
  m=np.asarray(Image.open(f))>127
  v=np.asarray(Image.open(out/p['valid_or_ignore']))>127
  neg=(~v if int(p['invert']) else v)&(np.asarray(Image.open(out/p['mark']))<=127)
  if p['source']=='Rifat':
   canvas=Image.new('L',(1000,1000));canvas.paste(Image.fromarray(np.uint8(neg)*255),co[uid])
   neg=np.asarray(canvas.resize(m.shape[::-1],Image.Resampling.NEAREST))>127
  assert m.shape==neg.shape
  qa.append(dict(id=uid,overlap_with_former_clear=int((m&neg).sum()),action='retire old clear pixels within new targets' if (m&neg).any() else 'no conflict'))
 text=io.StringIO();w=csv.DictWriter(text,fieldnames=list(a[0]));w.writeheader();w.writerows(a)
 z.writestr('annotations.csv',text.getvalue());z.writestr('Review_round2.html',cards)
 for file in (rv/'ProposedClear').glob('*.png'):z.writestr('ProposedClear/'+file.name,file.read_bytes())
 for n in ['Additional_marks.jpg','clear_audit.csv','Confirmations.jpg','Other.jpg','Hasan.jpg']:z.writestr(n,(rv/n).read_bytes())
 credit=(out/'08_Small_Lesions/README.md').read_text(encoding='utf-8-sig').split('## Image credits')[-1]
 z.writestr('READ_ME.txt','Extract and open Review_round2.html. The orange outline is the previous mask and cyan is the revised mask. Three earlier approvals are shown unchanged. Export decisions as Leafy_review_round2.csv. ProposedClear masks are reviewed clear areas with the old and new positive regions and a one-pixel buffer removed. No draft enters training automatically. Amber IDs in Additional_marks.jpg identify former conflicts. One or more selected areas are traced. Other pixels have unknown labels. No automatic training or uploads.\n'+credit)
save(rv/'conflicts.csv',qa)
print('Prior clear-overlap flags',[(q['id'],q['overlap_with_former_clear']) for q in qa if q['overlap_with_former_clear']])
with zipfile.ZipFile(root/'Leafy_round2.zip') as z:
 assert len(z.namelist())==112 and z.testzip() is None
 print('ZIP verified. 26 photos and 52 masks.')

