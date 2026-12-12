"""Known channels, reset and mask controls, and independent archival cross-check."""
from sweep import *
from numpy.polynomial.hermite import hermgauss


def normal_controls():
    rows=[]
    nodes,weights=hermgauss(96);weights/=np.sqrt(np.pi)
    for sigma in [.1,.5,1.,2.]:
        for pflip in [0.,.1,.5]:
            # Given equiprobable emitted sign +1, z=1+N(0,sigma²). Conditional entropy is even in z.
            z=1+sigma*np.sqrt(2)*nodes
            from scipy.special import expit
            prob=pflip+(1-2*pflip)*expit(2*z/sigma**2)
            rows.append(dict(sigma=sigma,flip_rate=pflip,js_bits=weights@bit_information(prob)))
    assert abs(rows[0]['js_bits']-1)<1e-8 and max(abs(r['js_bits']) for r in rows if r['flip_rate']==.5)<1e-12
    save('normal-channel.csv',rows)
    rows=[]
    for radius,angle in [(0,0),(.7,0),(.7,45),(.7,75),(.9,0),(.9,75)]:
        pole=radius*np.exp(1j*np.deg2rad(angle));state=np.zeros((24,256,2),complex)
        for t in range(9):
            if t:
                state=state*pole
                if t<=4:
                    for ix,order in enumerate(ORDERS):
                        role=order[t-1]
                        state[ix]+=(2*BITS[:,2*role:2*role+2]-1)/np.sqrt(2)
            mu=np.concatenate((state.real,state.imag),axis=2)
            key=(radius,angle,t)
            val,se,b=noisy_information(mu,.1,key,256)
            _,_,fixed=noisy_information(mu[:1],.1,key,512)
            test=permtests(mu[0],.1,key)
            rows.append(dict(radius=radius,angle=angle,clock=t,event=CLOCKS[t],joint_bits=val,mc_se=se,
                             mean_signal_energy=np.mean(np.sum(abs(state)**2,axis=-1)),
                             role0_high_JS_order0123=fixed[0],**test,**original_tests(mu[0],.1,key)))
            if t==0 or (radius==0 and t>=5):assert abs(val)<1e-10
    save('pole-channel.csv',rows)


def controls(task):
    name,seed=task
    root=folder(name,seed)
    base=initial(name,seed)
    sigma=.1*np.sqrt(np.mean(materialize(base)[8][0].astype(float)**2))
    # Pure random baseline on the prepared receiver's fixed noise scale.
    torch.manual_seed(T.stream(seed,f"random-baseline/{name}") % (2**31))
    virgin=Reader(name)
    rows=[]
    for arm,net in [('untrained',virgin),('prepared',base)]:
        for t,(mu,code) in enumerate(materialize(net)):
            joint,se,b=noisy_information(mu,sigma,('control',name,seed,arm,t),64)
            rows.append(dict(model=name,seed=seed,arm=arm,clock=t,port='state',joint_bits=joint,mc_se=se,
                             oldest_high_JS_order0123=noisy_information(mu[:1],sigma,('fixed',name,seed,arm,t),128)[2][0]))
            if code is not None:rows.append(dict(model=name,seed=seed,arm=arm,clock=t,port='greedy_prefix',
                 joint_bits=exact_output(code)[0],mc_se=0.,oldest_high_JS_order0123=exact_output(code[:1])[1][0]))
    # Mechanistic negative control: the clean role-0 high bit is never emitted to this model.
    masked=materialize(base,mask=True)
    for t in [1,4,8,12]:
        mu,code=masked[t]
        assert np.array_equal(mu,mu[:,np.arange(256)^128])
        v,se,b=noisy_information(mu,sigma,("masked",name,seed,t),64)
        assert abs(b[0])<1e-12
        rows.append(dict(model=name,seed=seed,arm="role0_high_bit_masked",clock=t,port="state",joint_bits=v,
                         mc_se=se,oldest_high_JS_order0123=0.))
    return rows


if __name__=="__main__":
    normal_controls()
    with ProcessPoolExecutor(4) as p:
        rows=[r for result in p.map(controls,[(m,s) for s in range(6) for m in MODELS]) for r in result]
    save('network-controls.csv',rows)
