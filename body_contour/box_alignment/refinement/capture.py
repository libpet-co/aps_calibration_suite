"""Collect consecutively delivered four-sensor base-link returns near the side bands."""
import io
import sys
import time

import numpy as np
import rclpy
from geometry_msgs.msg import TwistWithCovarianceStamped
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from tf2_ros import Buffer, TransformListener
from scipy.spatial.transform import Rotation

rclpy.init()
node = rclpy.create_node('vehicle021_box_refinement_capture')
buf = Buffer()
tf = TransformListener(buf, node)
goal = int(sys.argv[1])
self_output = '--after-self' in sys.argv[2:]
sides = ('top', 'front', 'left', 'right')
paired = '--paired' in sys.argv[2:]
if paired:
    sides = tuple(f'{stage}_{s}' for stage in ('raw','self') for s in sides)
stamps = {s: [] for s in sides}
clouds = {s: [] for s in sides}
matrices = {}
motion = []
origin = np.array([.15, 0, .16])
extent = np.array([.46, .412, .19])
def collect(side, msg):
    if len(stamps[side]) >= goal:
        return
    stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
    if stamps[side] and stamp <= stamps[side][-1]:
        return
    try:
        pose = buf.lookup_transform('base_link', msg.header.frame_id, rclpy.time.Time()).transform
    except Exception:
        return
    q = pose.rotation
    rot = Rotation.from_quat([q.x,q.y,q.z,q.w]).as_matrix()
    v = pose.translation
    tr = np.array([v.x,v.y,v.z])
    mat = np.column_stack([rot,tr])
    if side in matrices and not np.allclose(matrices[side], mat, atol=1e-8, rtol=0):
        raise RuntimeError('transform changed '+side)
    matrices[side] = mat
    fields = {f.name:f for f in msg.fields}
    formats = {2:'u1',4:'u2',7:'f4'}
    names = ['x','y','z'] + (['channel'] if 'channel' in fields else [])
    if not stamps[side]: print(side,msg.header.frame_id,[(f.name,f.datatype) for f in msg.fields],file=sys.stderr)
    dt = np.dtype(dict(names=names, formats=[('>' if msg.is_bigendian else '<') + formats[fields[k].datatype] for k in names],
                       offsets=[fields[k].offset for k in names], itemsize=msg.point_step))
    data = np.ndarray((msg.height,msg.width),dtype=dt,buffer=msg.data,strides=(msg.row_step,msg.point_step)).reshape(-1)
    center = (origin - tr) @ rot
    half = extent @ np.abs(rot) + .0001
    sel = np.ones(len(data),dtype=bool)
    for j, key in enumerate('xyz'):
        sel &= (data[key] >= center[j]-half[j]) & (data[key] <= center[j]+half[j])
    xyz = np.column_stack([data[k][sel] for k in 'xyz'])
    base = (xyz @ rot.T + tr).astype('f4')
    keep = np.any(xyz!=0,axis=1) & (np.abs(base-origin)<=extent).all(1) & (np.abs(base[:,1])>=.30)
    clouds[side].append(np.column_stack([base[keep],data['channel'][sel][keep] if 'channel' in names else np.zeros(keep.sum())]).astype('f4'))
    stamps[side].append(stamp)

def track(m):
    t=m.twist.twist
    motion.append([m.header.stamp.sec+m.header.stamp.nanosec*1e-9,t.linear.x,t.linear.y,t.linear.z,t.angular.x,t.angular.y,t.angular.z])

suffix='self_cropped/pointcloud_ex' if self_output else 'pointcloud_raw_ex'
def input_topic(key):
    if paired:
        stage,side=key.split('_')
        ending='self_cropped/pointcloud_ex' if stage=='self' else 'pointcloud_raw_ex'
    else:
        side,ending=key,suffix
    return f'/sensing/lidar/{side}/{ending}'
subs = [node.create_subscription(PointCloud2,input_topic(s),lambda m,s=s:collect(s,m),qos_profile_sensor_data) for s in sides]
subs.append(node.create_subscription(TwistWithCovarianceStamped,'/vehicle_velocity_converter/twist_with_covariance',track,qos_profile_sensor_data))
end=time.monotonic()+goal*.2+15
while min(map(len, stamps.values())) < goal and time.monotonic()<end:
    rclpy.spin_once(node, timeout_sec=.1)
node.destroy_node()
rclpy.shutdown()
assert all(len(t)==goal for t in stamps.values()) and len(motion)>10
motion=np.array(motion)
assert np.isfinite(motion).all() and np.max(np.abs(motion[:,1:]))<=.001
assert all(motion[0,0] < ts[0]+.5 and motion[-1,0]>ts[-1]-.5 for ts in stamps.values())
out={'motion':motion}
for s in sides:
    out[s]=np.concatenate(clouds[s])
    out[s+'_n']=np.array([len(x) for x in clouds[s]])
    out[s+'_stamps']=np.array(stamps[s])
    out[s+'_tf']=matrices[s]
b=io.BytesIO()
np.savez_compressed(b,**out)
sys.stdout.buffer.write(b.getvalue())
