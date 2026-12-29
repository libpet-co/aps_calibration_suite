import sys; sys.path.insert(0,'tools')
from load import *
D,meta,st,tf=load(sys.argv[1]); np.set_printoptions(precision=1,suppress=True,linewidth=200)
def fitplane(P,it=30,th=.012):
    w=abs(P[:,2])<.12; 
    for _ in range(it):
        A=np.c_[P[w][:,:2],np.ones(w.sum())]; c=np.linalg.lstsq(A,P[w][:,2],rcond=None)[0]; r=P[:,2]-np.c_[P[:,:2],np.ones(len(P))]@c; w=abs(r)<th
    return c,w.sum(),r[w].std()
print('== floor plane fitted per lidar on FAR floor (range from car side .8-4 m), z=ax+by+c : tilt deg about, height at own lidar foot, mm')
pl={}
for k in D:
    P=np.concatenate([D[k][i][1] for i in(0,1)]); T=np.array(meta[k]['T']); 
    r=np.hypot(P[:,0]-T[0,3],P[:,1]-T[1,3]); m=(r>.8)&(r<4)&(abs(P[:,2])<.15)
    c,n,s=fitplane(P[m]); pl[k]=c; print(k,'n',n,'slope_x %.2f deg slope_y %.2f deg'%(np.degrees(c[0]),np.degrees(c[1])),'height at origin %.1f mm, at own foot %.1f mm'%(c[2]*1e3,(c[0]*T[0,3]+c[1]*T[1,3]+c[2])*1e3),'std %.1f mm'%(s*1e3))
print('\n== side strips beside each side lidar: median z (mm), median intensity, n, by |y| bin and x bin')
for k,s in(('left',1),('right',-1)):
    a=np.concatenate([x[0] for x in D[k]]); B=np.concatenate([x[1] for x in D[k]]); y=B[:,1]*s
    f=B[:,2]<.13
    xb=np.arange(-.6,.61,.1); yb=[.30,.35,.40,.45,.5,.6,.7,.8,1.0,1.2,1.5]
    for name,v in(('z mm',B[:,2]*1e3),('int',a['intensity'].astype(float)),('n/frame',None)):
        print(k,name,'   x bins',xb[:-1])
        for j in range(len(yb)-1):
            row=[]
            for i in range(len(xb)-1):
                m=f&(y>=yb[j])&(y<yb[j+1])&(B[:,0]>=xb[i])&(B[:,0]<xb[i+1]); row.append(np.nan if m.sum()<20 else (m.sum()/len(D[k]) if v is None else np.median(v[m])))
            print('  |y| %.2f-%.2f'%(yb[j],yb[j+1]),np.array(row))
