import sys; sys.path.insert(0,'tools')
from load import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D,meta,st,tf=load('data/a1.npz'); fig,ax=plt.subplots(1,2,figsize=(20,10))
A=[];
for k in D:
    for i in(0,1):
        a,B=D[k][i][0],D[k][i][1]; A.append(np.c_[B,a['intensity']])
A=np.concatenate(A)
m=(A[:,2]>.25)&(A[:,2]<1.5)&(abs(A[:,0])<8)&(abs(A[:,1])<8); ax[0].scatter(A[m,0],A[m,1],s=1,c=A[m,2],cmap='viridis'); ax[0].set_title('objects z .25-1.5 m'); 
f=(abs(A[:,2])<.06)&(A[:,0]>-2.5)&(A[:,0]<4)&(abs(A[:,1])<3); s=ax[1].scatter(A[f,0],A[f,1],s=2,c=A[f,3],cmap='turbo',vmin=0,vmax=140); ax[1].set_title('floor intensity')
for x in ax: x.add_patch(plt.Rectangle((-.6,-.335),1.3,.67,fill=False,ec='r')); x.set_aspect('equal'); x.grid(alpha=.4); x.set_xlabel('x forward'); x.set_ylabel('y (+ = car LEFT)')
plt.tight_layout(); plt.savefig('photos/objs.png',dpi=65)
for name,q in(('LEFT',(A[:,1]>.5)),('RIGHT',(A[:,1]<-.5))):
    mm=m&q&(np.hypot(A[:,0],A[:,1])<3); print(name,'object points within 3 m:',mm.sum()); 
    if mm.sum(): h,xe,ye=np.histogram2d(A[mm,0],A[mm,1],bins=[np.arange(-3,3.1,.25),np.arange(-3,3.1,.25)]); o=np.argwhere(h>40); print('  cells (x,y):n',[(round(xe[i],2),round(ye[j],2),int(h[i,j])) for i,j in o][:24])
