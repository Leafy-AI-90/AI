"""Independent 3MF import with lib3mf 2.5 and STEP reimport in CadQuery 2.7."""
import lib3mf as lib, glob,cadquery as cq,csv,itertools
w=lib.get_wrapper()
with open('plate_checks.csv','w') as csvfile:
 c=csv.writer(csvfile);c.writerow(['Plate','Object count','Gap mm','Extent X mm','Extent Y mm','Mesh check'])
 for path in sorted(glob.glob('Plates/*.3mf')):
  model=w.CreateModel()
  reader=model.QueryReader('3mf')
  reader.ReadFromFile(path)
  assert model.GetUnit()==lib.ModelUnit.MilliMeter
  it=model.GetBuildItems();boxes=[]
  while it.MoveNext():
   item=it.GetCurrent();ob=item.GetObjectResource()
   assert ob.IsValid() and ob.IsManifoldAndOriented()
   b=item.GetOutbox();v=list(b.MinCoordinate);q=list(b.MaxCoordinate)
   assert abs(v[2])<.001 and q[2]>1-.001
   boxes.append((v,q))
  gap=min(max(max(v[d]-y[d],x[d]-q[d]) for d in (0,1)) for (v,q),(x,y) in itertools.combinations(boxes,2))
  assert gap>=4.99
  dims=[round(max(b[d] for a,b in boxes)-min(a[d] for a,b in boxes),2) for d in (0,1)]
  c.writerow([path,len(boxes),round(gap,2),*dims,'PASS'])
  print(path,len(boxes),dims)
for path,n in zip(sorted(glob.glob('STEP/*.step')),[5,8,3,2]):
 assembly=cq.importers.importStep(path)
 assert assembly.val().isValid() and len(assembly.solids().vals())==n
 print(path,n,'solids')
