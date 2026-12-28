from common import *
if __name__=='__main__':
 for tag in arms[1:]:
  end=time.monotonic()+1200
  while not (root/'Training'/tag/'locked.json').is_file():
   assert time.monotonic()<end,tag
   time.sleep(4)
  generate(tag)

