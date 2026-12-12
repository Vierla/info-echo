from terminal import *


def sensitivity(task):
    name,seed=task
    sigma0=np.sqrt(np.mean(materialize(initial(name,seed))[8][0].astype(float)**2))
    rows=[]
    for pair in ARMS:
        arm='/'.join(pair)
        m=branch_weights(name,seed,arm,1000,'junction')
        mu=materialize(m)[8][0]
        sigma1=np.sqrt(np.mean(mu.astype(float)**2))
        for scale,ruler in [(sigma0,'prepared'),(sigma1,'own')]:
            for eta in (.05,.1,.2):
                val,se,bits=noisy_information(mu,scale*eta,('paired-endpoint',seed),256)
                rows.append(dict(model=name,arm=arm,seed=seed,ruler=ruler,rms=scale,eta=eta,
                                 state_bits=val,mc_se=se,**dict(zip(BIT_COLS,bits))))
    return rows


if __name__=='__main__':
    with ProcessPoolExecutor(4) as p:out=list(p.map(sensitivity,[(m,s) for s in range(6) for m in MODELS]))
    save('endpoint-noise.csv',[x for rows in out for x in rows])
