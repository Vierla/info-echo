# does the CONTENT of later events change the imprint of earlier ones? (released states, right after four writes)
import sys,glob,numpy as np,collections
R=__import__('os').path.abspath(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','..'))+'/'; sys.path.insert(0,R+'analysis/additional'); import tagged_lib as T
OR=T.ORDERS.numpy();TB=T.TABLES.numpy(); res=collections.defaultdict(list)
for f in sorted(glob.glob(R+'raw/shared-coordinate-producers/observed-*.pt')):
    o=T.load(f); v=o['id'].rsplit('-seed',1)[0]; X=o['observed'][0].double().reshape(24,256,-1).numpy()
    tot=0;main=0;pair=np.zeros((4,4))
    for k in range(24):
        x=X[k]-X[k].mean(0); tot+=(x**2).sum()/256; S=TB[:,OR[k]]
        E=[np.stack([x[S[:,i]==s].mean(0) for s in range(4)]) for i in range(4)]; main+=sum((e**2).sum()/4 for e in E)
        for i in range(4):
            for j in range(i+1,4):
                c=np.stack([[x[(S[:,i]==s)&(S[:,j]==t)].mean(0) for t in range(4)] for s in range(4)]); pair[i,j]+=((c-E[i][:,None]-E[j][None])**2).sum()/16
    res[v].append((main/tot,pair.sum()/tot,1-main/tot-pair.sum()/tot,pair[0,1]/tot,pair[1,2]/tot,pair[2,3]/tot))
print('%-24s each write alone | two writes together | three or more || pairs 1-2 2-3 3-4'%'variant')
for v,q in sorted(res.items()): print('%-24s %.4f %.4f %.4f || %.4f %.4f %.4f'%((v,)+tuple(np.mean(q,0))))
