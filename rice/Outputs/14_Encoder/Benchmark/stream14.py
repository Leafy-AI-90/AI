from evaluate14 import *
if __name__=='__main__':
 for tag in sys.argv[1:]:
  if tag=='--wait':continue
  end=time.monotonic()+5400
  while not (training_paths[tag]/'locked.json').is_file():
   if '--wait' not in sys.argv:raise FileNotFoundError(training_paths[tag]/'locked.json')
   assert time.monotonic()<end
   time.sleep(5)
  generate(tag)
  evaluate(tag)

