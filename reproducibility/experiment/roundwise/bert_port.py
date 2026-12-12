"""Port sensitivity in the BERT-style model after direct state matching."""
from terminal import *


@torch.no_grad()
def views(net):
    fields=torch.cat([T.write_fields(tabs,orders),T.blank_fields((len(tabs),),4)],1)
    x=net.input(fields@E.T)+net.position[:8]
    kv=net.qkv(x).chunk(3,dim=-1)[1:]
    accessible=torch.cat(kv,-1).reshape(24,256,-1).numpy()
    last=net(fields)[0][:,-1].reshape(24,256,-1).numpy()
    return last,accessible


def run():
    records=[]
    for seed in range(6):
        prep=views(initial('tiny-bert',seed))
        for cond in ('intact','cleared'):
            for method in ('forward_kl','state_match'):
                arm=method+'/'+cond
                net=branch_weights('tiny-bert',seed,arm,1000,'junction')
                for label,mu,ref in zip(('last_token','prefix_keys_values'),views(net),prep):
                    rms=np.sqrt(np.mean(ref.astype(float)**2))
                    codes=np.array([np.unique(np.round(bank/rms,4),axis=0,return_inverse=True)[1] for bank in mu])
                    # Equal sum of standardized precision across the 16d and 256d recording ports.
                    sigma=.1*rms*np.sqrt(mu.shape[-1]/16)
                    val,se,_=noisy_information(mu,sigma,('bert-port',seed),128)
                    records.append(dict(seed=seed,arm=arm,port=label,dimensions=mu.shape[-1],sigma=sigma,
                        min_classes=min(len(set(x)) for x in codes),partition_bits=exact_output(codes)[0],
                        noisy_bits=val,mc_se=se))
    pd.DataFrame(records).to_csv(OUT/'results/bert-port.csv',index=False)
if __name__=='__main__':run()
