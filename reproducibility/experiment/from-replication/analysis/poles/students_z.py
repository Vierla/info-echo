# distilled students (Section 6) in the z-domain: discharge poles of the student GRU after the four writes, by arm
import sys, json, numpy as np, torch, collections
R=__import__('os').path.abspath(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'..','..'))+'/'; sys.path.insert(0,R+'analysis/additional'); import tagged_lib as T
dev=__import__('os').environ.get('DEVICE','cuda'); nets,slots=T.learning_students(R+'data/tagged-students',dev); g={a:k for k,v in T.ARM_GROUPS.items() for a in v}
folder=T.run_folder(R+'data/tagged-students')/'checkpoints'; init=T.Students([T.load(folder/f'receiver-seed{s}.pt') for s in range(6)],dev)
tabs=T.TABLES.repeat(24,1).to(dev); orders=T.ORDERS.repeat_interleave(256,0).to(dev); F=torch.cat([T.write_fields(tabs,orders),T.blank_fields(len(tabs),16,dev)],1)
def traj(net):
    x=F@net.port.T; h=torch.zeros(net.B,len(x),32,dtype=torch.float64,device=dev); out=[]
    with torch.no_grad():
        for t in range(x.shape[1]):
            h=net.step(h,x[None,:,t].expand(net.B,-1,-1)); out.append(h)
    return torch.stack(out,2)[:,:,3:]                                                   # (B,6144,17,32): after the last write, then 16 blanks
def pencil(S):                                                                          # S (6144,T,32), centred over tables within order
    S=S.reshape(24,256,S.shape[1],32); S=(S-S.mean(1,keepdim=True)).reshape(6144,-1,32); L=6
    H0=torch.cat([S[:,i:i+L].reshape(-1,L*32) for i in (0,4,8)]); H1=torch.cat([S[:,i+1:i+1+L].reshape(-1,L*32) for i in (0,4,8)])
    ev,Q=torch.linalg.eigh(H0.T@H0); ev,Q=ev.flip(0),Q.flip(1); r=min(30,int((torch.cumsum(ev,0)/ev.sum()<1-1e-5).sum())+1); Q=Q[:,:r]; A=torch.linalg.lstsq(H0@Q,H1@Q).solution.T
    lam,VV=torch.linalg.eig(A); amp=torch.linalg.solve(VV,(S[:,:L].reshape(-1,L*32)@Q).T.to(VV.dtype)).abs().pow(2).mean(1)*(Q[:32].to(VV.dtype)@VV).abs().pow(2).sum(0); w=(amp/amp.sum()).cpu().numpy(); z=lam.cpu().numpy(); a=np.abs(np.degrees(np.angle(z)))
    keep=float((S[:,8].pow(2).sum()/S[:,0].pow(2).sum()).sqrt())
    return float((w*abs(z)).sum()),float((w*a).sum()),float(w[a>1].sum()),float(abs(z).max()),keep
res=collections.defaultdict(list)
for name,net,lab in (('initial',init,None),('final',nets,slots)):
    S=traj(net)
    for b in range(net.B):
        k='before adaptation' if lab is None else g[lab[b][1]]; res[k].append(pencil(S[b].double()))
out={k:np.mean(v,0).tolist()+[len(v)] for k,v in res.items()}; json.dump(out,open('students_z.json','w'))
for k,v in out.items(): print('%-22s n=%d  mean |pole| %.3f  mean angle %.1f deg  share with angle %.2f  largest |pole| %.3f  amplitude kept after 8 blanks %.3f'%(k,v[5],v[0],v[1],v[2],v[3],v[4]))
