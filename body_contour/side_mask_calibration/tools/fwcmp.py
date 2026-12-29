import sys; sys.path.insert(0,'tools')
import numpy as np
np.set_printoptions(linewidth=180)
def rep(name,P,I,s):
    x,y,z=P[:,0],P[:,1]*s,P[:,2]; b=(x>-.6)&(x<.15)&(abs(z)<.14); far=b&(y>.55)&(y<.8); z0=np.median(z[far]); n=b&(y>.35)&(y<.40); zz=(z[n]-z0)*100; ii=I[n]; out=[]
    for a,c in((0,20),(20,60),(60,120),(120,180),(180,256)):
        k=(ii>=a)&(ii<c); out.append('%5s/%5d'%('%.1f'%np.median(zz[k]) if k.sum()>30 else '-',k.sum()))
    print(f'{name:34s} far floor {z0*100:+.1f}cm I_far {np.median(I[far]):4.0f} | near-strip lift cm/n by intensity 0-20,20-60,60-120,120-180,180+:',' '.join(out),'| p99 lift %.1f  >6.5cm %.2f%%  corr %.2f'%(np.percentile(zz,99),100*(zz>6.5).mean(),np.corrcoef(ii,zz)[0,1]))
from load import load
D,meta,_,_=load('data/a1.npz')
for k,s in(('right',-1),('left',1)): rep('016 old fw 12-28 '+k,np.concatenate([x[1] for x in D[k]]),np.concatenate([x[0]['intensity'] for x in D[k]]).astype(float),s)
B='/home/qing/work/aps017-false-brake-20261221/'
for c in('016','017','019'):
    q=np.load(B+f'raw_{c}.npz')
    for k in q.files:
        a=q[k]
        if a.ndim==2 and a.shape[1]>=4 and k in('self','right','left'):
            s=-1 if (k!='left' and np.median(a[:,1])<0) else 1
            rep(f'{c} old fw 12-21 {k}',a[:,:3].astype(float),a[:,3].astype(float),s)
l=np.load('/home/qing/work/aps001-false-stop-20261224/aps001_live_scan.npz')
for k,s in(('right',-1),('left',1)): rep('001 new fw 12-24 '+k,l[k][:,:3].astype(float),l[k][:,3].astype(float),s)
