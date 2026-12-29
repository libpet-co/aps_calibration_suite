# listen-only capture, writes one npz to stdout
import sys,time,io,json,os
out=os.fdopen(os.dup(1),'wb'); os.dup2(2,1)
import numpy as np, rclpy
from rclpy.node import Node
from rclpy.qos import *
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage
NF=int(os.environ.get('NF','25')); FULL=int(os.environ.get('FULL','2')); TMAX=float(os.environ.get('TMAX','25'))
rclpy.init(); n=Node('diag_ro_cap')
q=QoSProfile(depth=5,reliability=ReliabilityPolicy.BEST_EFFORT)
ql=QoSProfile(depth=100,reliability=ReliabilityPolicy.RELIABLE,durability=DurabilityPolicy.TRANSIENT_LOCAL)
raw={k:[] for k in('left','right','front','top')}; meta={}; states=[]; tfs={}
def cb(k):
    def f(m):
        if len(raw[k])>=NF: return
        raw[k].append((m.header.stamp.sec*10**9+m.header.stamp.nanosec,bytes(m.data)))
        if k not in meta: meta[k]=dict(frame=m.header.frame_id,step=m.point_step,w=m.width,h=m.height,fields=[(x.name,x.offset,x.datatype,x.count) for x in m.fields])
    return f
subs=[n.create_subscription(PointCloud2,f'/sensing/lidar/{k}/pointcloud_raw_ex',cb(k),q) for k in raw]
n.create_subscription(String,'/aps_proximity_stop/state',lambda m:states.append((time.time_ns(),m.data)),q)
def tf(m):
    for t in m.transforms:
        a=t.transform; tfs[t.child_frame_id]=(t.header.frame_id,[a.translation.x,a.translation.y,a.translation.z,a.rotation.x,a.rotation.y,a.rotation.z,a.rotation.w])
n.create_subscription(TFMessage,'/tf_static',tf,ql)
t0=time.time()
while time.time()-t0<TMAX and (min(len(v) for v in raw.values())<NF or time.time()-t0<4): rclpy.spin_once(n,timeout_sec=0.1)
def mat(v):
    x,y,z,w=v[3:]; R=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
    T=np.eye(4);T[:3,:3]=R;T[:3,3]=v[:3];return T
def tob(f):
    T=np.eye(4)
    while f!='base_link' and f in tfs: p,v=tfs[f]; T=mat(v)@T; f=p
    return T,f
DT={1:'i1',2:'u1',3:'<i2',4:'<u2',5:'<i4',6:'<u4',7:'<f4',8:'<f8'}
res={}
for k,l in raw.items():
    if not l: continue
    m=meta[k]; dt=np.dtype({'names':[f[0] for f in m['fields']],'formats':[DT[f[2]] for f in m['fields']],'offsets':[f[1] for f in m['fields']],'itemsize':m['step']})
    T,root=tob(m['frame']); m['T']=T.tolist(); m['root']=root; m['n']=len(l); m['counts']=[]
    for i,(ts,b) in enumerate(l):
        a=np.frombuffer(b,dt); m['counts'].append(int(len(a)))
        P=np.stack([a['x'],a['y'],a['z']],1).astype('f8'); ok=np.isfinite(P).all(1)&((P**2).sum(1)>1e-4)
        B=np.where(ok[:,None],P,0)@T[:3,:3].T+T[:3,3]
        if i>=FULL: ok&=(B[:,0]>-1.3)&(B[:,0]<1.6)&(abs(B[:,1])<1.5)&(B[:,2]>-0.35)&(B[:,2]<0.6)
        else: ok&=(np.linalg.norm(B[:,:2],axis=1)<12)
        idx=np.nonzero(ok)[0]
        cols=[f[0] for f in m['fields']]
        res[f'{k}_{i}']=a[idx][cols].copy().astype([(c,dt[c]) for c in cols]); res[f'{k}_{i}_idx']=idx.astype('i4'); res[f'{k}_{i}_ts']=np.int64(ts)
b=io.BytesIO(); np.savez_compressed(b,meta=json.dumps(meta),states=json.dumps(states),tfs=json.dumps(tfs),**res); out.write(b.getvalue()); out.flush()
sys.stderr.write(json.dumps({k:{kk:vv for kk,vv in v.items() if kk!='T'} for k,v in meta.items()})[:3000]+f'\nstates {len(states)} bytes {b.tell()}\n')
