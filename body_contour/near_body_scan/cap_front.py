# Read-only capture script: runs on vehicle from stdin, writes one compressed npz to stdout
import sys, time, io, json, os
out = os.fdopen(os.dup(1), 'wb')
os.dup2(2, 1)
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage

rclpy.init()
n = Node('diag_ro_front_noise')
q = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
ql = QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)

TOPICS = {
    'front_raw': ('/sensing/lidar/front/pointcloud_raw_ex', 25, 3),
    'front_self': ('/sensing/lidar/front/self_cropped/pointcloud_ex', 10, 2),
    'front_mirror': ('/sensing/lidar/front/mirror_cropped/pointcloud_ex', 10, 2),
    'front_sync': ('/sensing/lidar/front/pointcloud_before_sync', 10, 2),
    'left_raw': ('/sensing/lidar/left/pointcloud_raw_ex', 5, 1),
    'right_raw': ('/sensing/lidar/right/pointcloud_raw_ex', 5, 1),
    'top_raw': ('/sensing/lidar/top/pointcloud_raw_ex', 5, 1),
}
raw = {k: [] for k in TOPICS}
meta = {}
states = []
tfs = {}

def cb(k, limit):
    def f(m):
        if len(raw[k]) >= limit:
            return
        raw[k].append((m.header.stamp.sec * 10**9 + m.header.stamp.nanosec, bytes(m.data)))
        if k not in meta:
            meta[k] = dict(
                frame=m.header.frame_id,
                step=m.point_step,
                w=m.width,
                h=m.height,
                fields=[(x.name, x.offset, x.datatype, x.count) for x in m.fields],
            )
    return f

subs = [n.create_subscription(PointCloud2, topic, cb(k, lim), q) for k, (topic, lim, _) in TOPICS.items()]
n.create_subscription(String, '/aps_proximity_stop/state', lambda m: states.append((time.time_ns(), m.data)), q)
def tf_cb(m):
    for t in m.transforms:
        a = t.transform
        tfs[t.child_frame_id] = (
            t.header.frame_id,
            [a.translation.x, a.translation.y, a.translation.z,
             a.rotation.x, a.rotation.y, a.rotation.z, a.rotation.w],
        )
n.create_subscription(TFMessage, '/tf_static', tf_cb, ql)

t0 = time.time()
TMAX = float(os.environ.get('TMAX', '15'))
while time.time() - t0 < TMAX:
    rclpy.spin_once(n, timeout_sec=0.05)
    if all(len(raw[k]) >= TOPICS[k][1] for k in ('front_raw', 'front_self', 'left_raw', 'right_raw')) and time.time() - t0 > 3.5:
        if all(len(raw[k]) >= min(TOPICS[k][1], 5) for k in TOPICS if len(raw[k]) > 0):
            if len(raw['front_raw']) >= TOPICS['front_raw'][1]:
                break

def mat(v):
    x, y, z, w = v[3:]
    R = np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = v[:3]
    return T

def tob(f):
    T = np.eye(4)
    while f != 'base_link' and f in tfs:
        p, v = tfs[f]
        T = mat(v) @ T
        f = p
    return T, f

DT = {1: 'i1', 2: 'u1', 3: '<i2', 4: '<u2', 5: '<i4', 6: '<u4', 7: '<f4', 8: '<f8'}
res = {}
for k, l in raw.items():
    if not l:
        continue
    m = meta[k]
    dt = np.dtype({
        'names': [f[0] for f in m['fields']],
        'formats': [DT[f[2]] for f in m['fields']],
        'offsets': [f[1] for f in m['fields']],
        'itemsize': m['step'],
    })
    T, root = tob(m['frame'])
    m['T'] = T.tolist()
    m['root'] = root
    m['n'] = len(l)
    m['counts'] = []
    full_n = TOPICS[k][2]
    for i, (ts, b) in enumerate(l):
        a = np.frombuffer(b, dt)
        m['counts'].append(int(len(a)))
        P = np.stack([a['x'], a['y'], a['z']], 1).astype('f8')
        r2 = (P**2).sum(1)
        ok = np.isfinite(P).all(1) & (r2 > 1e-6)
        B = np.where(ok[:, None], P, 0) @ T[:3, :3].T + T[:3, 3]
        if i >= full_n:
            ok &= (np.hypot(B[:, 0], B[:, 1]) < 3.0) & (B[:, 2] > -0.5) & (B[:, 2] < 2.2)
        else:
            ok &= (np.hypot(B[:, 0], B[:, 1]) < 8.0) & (B[:, 2] > -0.5) & (B[:, 2] < 2.5)
        idx = np.nonzero(ok)[0]
        cols = [f[0] for f in m['fields']]
        res[f'{k}_{i}'] = a[idx][cols].copy().astype([(c, dt[c]) for c in cols])
        res[f'{k}_{i}_ts'] = np.int64(ts)

buf = io.BytesIO()
np.savez_compressed(buf, meta=json.dumps(meta), states=json.dumps(states[-5:]), tfs=json.dumps(tfs), **res)
out.write(buf.getvalue())
out.flush()
sys.stderr.write(json.dumps({k: dict(n=v['n'], frame=v['frame'], root=v['root'], counts=v['counts'][:3]) for k, v in meta.items()}) + f"\nbytes={buf.tell()}\n")
