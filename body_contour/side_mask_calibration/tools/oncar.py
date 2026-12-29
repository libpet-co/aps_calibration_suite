# runs ON the car from stdin: listen only, compute in memory, print text only, no files
import os,time,json,collections
import numpy as np, rclpy
from rclpy.node import Node
from rclpy.qos import *
from sensor_msgs.msg import PointCloud2
from tf2_msgs.msg import TFMessage
np.set_printoptions(precision=1,suppress=True,linewidth=190); np.seterr(all='ignore')
import warnings; warnings.filterwarnings('ignore')
NF=int(os.environ.get('NF','30')); rclpy.init(); n=Node('diag_ro_calc')
raw={k:[] for k in('left','right','front')}; tfs={}
def cb(k):
    def f(m):
        if len(raw[k])<NF: raw[k].append((m.header.frame_id,bytes(m.data)))
    return f
S=[n.create_subscription(PointCloud2,f'/sensing/lidar/{k}/pointcloud_raw_ex',cb(k),QoSProfile(depth=5,reliability=ReliabilityPolicy.BEST_EFFORT)) for k in raw]
def tf(m):
    for t in m.transforms: a=t.transform; tfs[t.child_frame_id]=(t.header.frame_id,[a.translation.x,a.translation.y,a.translation.z,a.rotation.x,a.rotation.y,a.rotation.z,a.rotation.w])
n.create_subscription(TFMessage,'/tf_static',tf,QoSProfile(depth=100,reliability=ReliabilityPolicy.RELIABLE,durability=DurabilityPolicy.TRANSIENT_LOCAL))
t0=time.time()
while time.time()-t0<20 and min(len(v) for v in raw.values())<NF: rclpy.spin_once(n,timeout_sec=0.1)
def mat(v):
    x,y,z,w=v[3:]; T=np.eye(4); T[:3,:3]=[[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]]; T[:3,3]=v[:3]; return T
def tob(f):
    T=np.eye(4)
    while f in tfs and f!='base_link': p,v=tfs[f]; T=mat(v)@T; f=p
    return T
dt=np.dtype({'names':['x','y','z','i','rt','ch','az','el','d'],'formats':['<f4','<f4','<f4','u1','u1','<u2','<f4','<f4','<f4'],'offsets':[0,4,8,12,13,14,16,20,24],'itemsize':32})
print(time.strftime('%F %T'),{k:len(v) for k,v in raw.items()})
C={}
for k,l in raw.items():
    T=tob(l[0][0]); A=[];F=[]
    for i,(f,b) in enumerate(l):
        a=np.frombuffer(b,dt); P=np.stack([a['x'],a['y'],a['z']],1).astype('f8'); r=np.linalg.norm(P,axis=1); ok=np.isfinite(r)&(r>.05)&(r<6); A.append(np.c_[P[ok],a['i'][ok],a['ch'][ok],a['az'][ok]]); F.append(np.full(ok.sum(),i))
    A=np.concatenate(A); C[k]=dict(T=T,P=A[:,:3],i=A[:,3],ch=A[:,4].astype(int),az=A[:,5],f=np.concatenate(F),B=A[:,:3]@T[:3,:3].T+T[:3,3])
def band(B,s):
    y=B[:,1]*s; return (B[:,0]>=-.4)&(B[:,0]<=.6)&(y>=.35)&(y<=.40)&(B[:,2]>=.065)&(B[:,2]<=.4)
for k,s in(('left',1),('right',-1)):
    c=C[k]; B=c['B']; T=c['T']; h=np.hypot(B[:,0]-T[0,3],B[:,1]-T[1,3]); y=B[:,1]*s
    far=(h>.45)&(h<2.0)&(abs(B[:,2])<.06)&(y>.45)
    p=np.zeros(3); w=far.copy()
    for _ in range(12):
        p=np.linalg.lstsq(np.c_[B[w][:,:2],np.ones(w.sum())],B[w][:,2],rcond=None)[0]; w=far&(abs(B[:,2]-np.c_[B[:,:2],np.ones(len(B))]@p)<.015)
    U=(B-T[:3,3]); r=np.linalg.norm(U,axis=1); U=U/r[:,None]; den=p[0]*U[:,0]+p[1]*U[:,1]-U[:,2]; t=(T[2,3]-p[0]*T[0,3]-p[1]*T[1,3]-p[2])/den
    fl=(den>.15)&(y>.30)&(t>.2)&(t<3)&(t-r<.12)&(t-r>-.06); e=(t-r)*1e3
    bm=band(B,s)&fl; nb=np.bincount(c['f'][band(B,s)],minlength=NF)
    print(f'\n##### {k}: plane from floor .45-2 m: tilt x {np.degrees(p[0]):.2f} y {np.degrees(p[1]):.2f} deg, offset {p[2]*1e3:.1f} mm; band pts/frame median {np.median(nb):.0f} range {nb.min()}-{nb.max()}')
    rb=[.2,.28,.31,.34,.37,.40,.45,.5,.6,.8,1.2,2,3]; ib=[0,9,16,40,80,130,200,256]
    print('range error mm (expected floor range - measured; + = reads short). rows = expected range m, cols = intensity bins',ib)
    for a,b in zip(rb[:-1],rb[1:]):
        if (fl&(t>=a)&(t<b)).sum()<30: continue
        m=fl&(t>=a)&(t<b); row=[np.median(e[m&(c['i']>=i0)&(c['i']<i1)]) if (m&(c['i']>=i0)&(c['i']<i1)).sum()>30 else np.nan for i0,i1 in zip(ib[:-1],ib[1:])]
        cnt=[int((m&(c['i']>=i0)&(c['i']<i1)).sum()/NF) for i0,i1 in zip(ib[:-1],ib[1:])]
        print(f'  {a:.2f}-{b:.2f} all {np.median(e[m]):6.1f} p90 {np.percentile(e[m],90):6.1f}',np.array(row),'n',cnt)
    print(' band pts: expected range pct',np.percentile(t[bm],[0,10,50,90,100])*1e3,'range error pct',np.percentile(e[bm],[0,10,50,90,100]),'incidence deg pct',np.percentile(np.degrees(np.arccos(np.clip(-U[bm][:,2],-1,1))),[0,50,100]))
    # counterfactual 1: best rigid (z, roll, pitch) correction on ALL floor .2-2m, equal weight per range bin
    q=fl&(t<2); wb=np.digitize(t,rb); W=np.zeros(len(t)); 
    for j in np.unique(wb[q]): mm=q&(wb==j); W[mm]=1/np.sqrt(mm.sum())
    X=np.c_[B[:,:2],np.ones(len(B))]; g=np.linalg.lstsq(X[q]*W[q][:,None],B[q][:,2]*W[q],rcond=None)[0]; B2=B.copy(); B2[:,2]-=X@g
    fz=fl&(t>.6)&(t<2)
    print(f' A) best rigid fix: tilt {np.degrees(g[0]):.2f}/{np.degrees(g[1]):.2f} deg dz {g[2]*1e3:.1f} mm -> band pts/frame {np.median(np.bincount(c["f"][band(B2,s)],minlength=NF)):.0f}; far floor median z becomes {np.median(B2[fz][:,2])*1e3:.1f} mm (was {np.median(B[fz][:,2])*1e3:.1f})')
    for dz in(5,10,15,20,25,30):
        B3=B.copy(); B3[:,2]-=dz/1e3; print(f'    lower whole lidar {dz} mm -> band pts/frame {np.median(np.bincount(c["f"][band(B3,s)],minlength=NF)):.0f}',end=';')
    # counterfactual 2: remove only the range error (push points out along the ray by median error of its (range,intensity) cell)
    cell=np.digitize(t,rb)*100+np.digitize(c['i'],ib); corr=np.zeros(len(t))
    for j in np.unique(cell[fl]): mm=fl&(cell==j); corr[mm]=np.median(e[mm])/1e3
    B4=B+U*corr[:,None]; print(f'\n B) range-only fix by (range,intensity): band pts/frame {np.median(np.bincount(c["f"][band(B4,s)],minlength=NF)):.0f}')
    # band points not explained by floor
    un=band(B,s)&~fl; print(' band pts not floor-like:',int(un.sum()),'over',NF,'frames'); 
    ks=collections.Counter(zip(c['ch'][band(B,s)].tolist(),(c['az'][band(B,s)]//2*2).astype(int).tolist())); print(' ray cells (ch,az2deg) in band:',len(ks),'top',[(a,round(v/NF,1)) for a,v in ks.most_common(14)])
# same floor cells seen by front and side lidars
print('\n##### overlap: side minus front height on the same 10 cm floor cells (mm)')
def grid(c):
    B=c['B']; T=c['T']; h=np.linalg.norm(B-T[:3,3],axis=1); m=(abs(B[:,2])<.06)&(h>.8)&(h<4); q=np.floor(B[m][:,:2]*10).astype(int); g=collections.defaultdict(list)
    for (a,b),z in zip(map(tuple,q),B[m][:,2]): g[(a,b)].append(z)
    return {k:(np.median(v)) for k,v in g.items() if len(v)>=20}
G={k:grid(c) for k,c in C.items()}
for a,b in(('left','front'),('right','front'),('left','right')):
    K=[k for k in G[a] if k in G[b]]
    if len(K)<10: print(a,b,'cells',len(K)); continue
    d=np.array([G[a][k]-G[b][k] for k in K])*1e3; XY=np.array(K)/10; f=np.linalg.lstsq(np.c_[XY-XY.mean(0),np.ones(len(K))],d/1e3,rcond=None)[0]
    print(a,'-',b,'cells',len(K),'median %.1f p10 %.1f p90 %.1f mm; relative tilt %.2f/%.2f deg'%(np.median(d),*np.percentile(d,[10,90]),*np.degrees(f[:2])))
