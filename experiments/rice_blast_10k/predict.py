from classify import predict
from expand import score
from extract import features,network
from area import infer,fraction
from PIL import Image
import numpy as np,sys,json
im=Image.open(sys.argv[1]).convert('RGB').resize((192,192))
x=features(network('resnet18'),[np.array(im)])
h=np.load('expanded.npz');s=score(x,h)[0]
print('Expanded blast flag',bool(s>=h['threshold']),'uncalibrated score',float(s))
print('F1 blast flag',bool(s>=json.load(open('f1.json'))['threshold']))
b=json.load(open('metrics.json'))['models']['resnet18']['threshold']
print('Original blast flag',bool(predict(x,np.load('resnet18.npz'))[0]>=b))
p=infer([np.array(im)])[0];p[1]&=p[0]
print('Independent spot area, % of visible target leaf',fraction(p))
for name,mask in zip(['leaf','spot'],p):Image.fromarray(mask.numpy()).save(name+'.png')
