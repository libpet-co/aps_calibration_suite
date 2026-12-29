import sys; sys.path.insert(0,'tools')
from load import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D,meta,st,tf=load('data/a1.npz')
fig,ax=plt.subplots(2,3,figsize=(21,15)); g=.015
for r,(k,s) in enumerate((('right',-1),('left',1))):
    # full frames 0,1 (12 m) + near region of all frames
    a=np.concatenate([x[0]['intensity'] for x in D[k]]).astype(float); ch=np.concatenate([x[0]['channel'] for x in D[k]]); B=np.concatenate([x[1] for x in D[k]]); y=B[:,1]*s
    m=(abs(B[:,2])<.13)&(y>.28)&(y<1.5)&(B[:,0]>-1.3)&(B[:,0]<1.5); X=B[m,0];Y=y[m];Z=B[m,2]*1e3;I=a[m]
    xb=np.arange(-1.3,1.5+g,g); yb=np.arange(.28,1.5+g,g); n,_,_=np.histogram2d(X,Y,[xb,yb])
    for c,(v,t,vm) in enumerate(((I,'intensity',(0,160)),(Z,'height mm',(-20,80)),(None,'points per frame',(0,3)))):
        if v is None: M=n/len(D[k])
        else: M=np.histogram2d(X,Y,[xb,yb],weights=v)[0]/np.where(n>0,n,np.nan)
        h=ax[r,c].imshow(M.T,origin='lower',extent=[xb[0],xb[-1],yb[0],yb[-1]],vmin=vm[0],vmax=vm[1],cmap='turbo',aspect='equal'); plt.colorbar(h,ax=ax[r,c],shrink=.4)
        ax[r,c].set_title(f'{k} lidar: {t}'); ax[r,c].set_xlabel('x forward (m)'); ax[r,c].set_ylabel('|y| (m)'); ax[r,c].add_patch(plt.Rectangle((-.4,.35),1.0,.05,fill=False,ec='w',lw=1.5))
        T=np.array(meta[k]['T']); ax[r,c].plot(T[0,3],.285,'w^',ms=12); 
        hit=(X>=-.4)&(X<=.6)&(Y>=.35)&(Y<=.40)&(Z>=65); ax[r,c].plot(X[hit],Y[hit],'m.',ms=2)
plt.tight_layout(); plt.savefig('photos/bev.png',dpi=62)
