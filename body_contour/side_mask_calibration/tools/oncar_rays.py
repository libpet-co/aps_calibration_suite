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
raw={k:[] for k in('left','right')}; tfs={}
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

for k,s,chs,azs in(('left',1,range(0,16),range(-14,16,2)),('right',-1,range(4,22),range(-14,16,2))):
    c=C[k]; B=c['B']; T=c['T']; h=np.hypot(B[:,0]-T[0,3],B[:,1]-T[1,3]); y=B[:,1]*s
    far=(h>.45)&(h<2.0)&(abs(B[:,2])<.06)&(y>.45); w=far.copy()
    for _ in range(12):
        p=np.linalg.lstsq(np.c_[B[w][:,:2],np.ones(w.sum())],B[w][:,2],rcond=None)[0]; w=far&(abs(B[:,2]-np.c_[B[:,:2],np.ones(len(B))]@p)<.015)
    U=(B-T[:3,3]); r=np.linalg.norm(U,axis=1); U=U/r[:,None]; den=p[0]*U[:,0]+p[1]*U[:,1]-U[:,2]; t=(T[2,3]-p[0]*T[0,3]-p[1]*T[1,3]-p[2])/den
    hit=(B[:,0]>=-.4)&(B[:,0]<=.6)&(y>=.35)&(y<=.40)&(B[:,2]>=.065)&(B[:,2]<=.4)
    az=np.degrees(c['az'])
    print('\n#####',k,'az range',az.min(),az.max(),'hit az pct',np.percentile(az[hit],[0,25,50,75,100]),'hit ch',np.unique(c['ch'][hit]))
    hh=np.histogram2d(c['ch'][hit],az[hit],bins=[np.arange(-.5,96),np.arange(-180,181,3)])[0]
    for i,j in np.argwhere(hh>NF*.3): 
        m=(c['ch']==i)&(az>=-180+3*j)&(az<-177+3*j); g=m&(t>0)
        print(f' ch{i} az{-180+3*j}: hits/frame {hh[i,j]/NF:.1f} of {m.sum()/NF:.1f}; pos',np.median(B[m&hit],axis=0)*1e3,'mm | measured r %.0f expected floor r %.0f | z pct of ALL returns in cell'%(np.median(r[g])*1e3,np.median(t[g])*1e3),np.percentile(B[m][:,2]*1e3,[2,25,50,75,98]),'int',np.percentile(c['i'][m],[5,50,95]))
    # azimuth profile along each hit channel: height + intensity, 3 deg cells, to see whether the hit is a smooth continuation of the floor
    for i in np.unique(np.argwhere(hh>NF*.3)[:,0]):
        zz=[];ii=[];xx=[]
        cen=np.median(az[hit&(c['ch']==i)])
        for a in np.arange(cen-24,cen+25,3):
            m=(c['ch']==i)&(abs(az-a)<1.5); zz.append(np.median(B[m][:,2])*1e3 if m.sum()>5 else np.nan); ii.append(np.median(c['i'][m]) if m.sum()>5 else np.nan); xx.append(np.median(B[m][:,0])*1e3 if m.sum()>5 else np.nan)
        print(f'  ch{i} around az {cen:.0f}: x',np.array(xx).round(0),'\n      z',np.array(zz),'\n      I',np.array(ii))
    # same range, sort by intensity, restricted to same x window on both sides of lidar
    ok=(t>.33)&(t<.40)&(t-r<.12)&(t-r>-.06)&(y>.3)
    print(' within 0.33-0.40 m: corr(intensity, error) = %.2f'%np.corrcoef(c['i'][ok],(t-r)[ok])[0,1])
    # rigid fit residual by range
    fl=(den>.15)&(y>.30)&(t>.2)&(t<2)&(t-r<.12)&(t-r>-.06); rb=np.array([.31,.35,.40,.5,.7,1.0,1.4,2.0]); wb=np.digitize(t,rb); W=np.zeros(len(t))
    for j in np.unique(wb[fl]): mm=fl&(wb==j); W[mm]=1/np.sqrt(mm.sum())
    X=np.c_[B[:,:2],np.ones(len(B))]; g=np.linalg.lstsq(X[fl]*W[fl][:,None],B[fl][:,2]*W[fl],rcond=None)[0]; z2=B[:,2]-X@g
    print(' height by range bin',rb,'\n   now      ',np.array([np.median(B[fl&(wb==j)][:,2])*1e3 for j in range(1,8)]),'\n   best pose',np.array([np.median(z2[fl&(wb==j)])*1e3 for j in range(1,8)]),'pose change tilt %.2f/%.2f deg dz %.0f mm'%(np.degrees(g[0]),np.degrees(g[1]),g[2]*1e3))
