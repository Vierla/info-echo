import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from base import *
import collections,glob
res=collections.defaultdict(list)
for f in sorted(glob.glob(R+'raw/shared-coordinate-producers/observed-*.pt')):
    o=torch.load(f,map_location='cpu',weights_only=False); x=o['observed'][0].double().reshape(24,256,-1)
    res[o['id'].rsplit('-seed',1)[0]].append(float(((x-x.mean(0,keepdim=True))**2).sum()/((x-x.mean((0,1),keepdim=True))**2).sum()))
json.dump({k:float(np.mean(v)) for k,v in res.items()},open('order.json','w')); print({k:round(float(np.mean(v)),4) for k,v in res.items()})
