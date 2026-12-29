import json
import numpy as np

def load_car(path):
    d = np.load(path, allow_pickle=True)
    meta = json.loads(str(d['meta']))
    Tf = np.array(meta['front_raw']['T'])
    orig = Tf[:3, 3]
    n = meta['front_raw']['n']
    frames = []
    for i in range(n):
        a = d[f'front_raw_{i}']
        P = np.stack([a['x'], a['y'], a['z']], 1).astype('f8')
        B = P @ Tf[:3, :3].T + orig
        r = np.linalg.norm(P, axis=1)
        frames.append(dict(B=B, P=P, r=r, I=a['intensity'], ch=a['channel'], el=a['elevation'], az=a['azimuth']))
    return orig, Tf, frames

def fit_floor(frames, orig, f_ids):
    Bs = np.concatenate([frames[i]['B'] for i in f_ids])
    r_xy = np.hypot(Bs[:,0] - orig[0], Bs[:,1] - orig[1])
    seed = (r_xy > 1.2) & (r_xy < 3.0) & (np.abs(Bs[:,2]) < 0.08)
    p = np.zeros(3); w = seed.copy()
    for _ in range(10):
        p = np.linalg.lstsq(np.c_[Bs[w,:2], np.ones(w.sum())], Bs[w,2], rcond=None)[0]
        w = seed & (np.abs(Bs[:,2] - (p[0]*Bs[:,0] + p[1]*Bs[:,1] + p[2])) < 0.015)
    return p

def eval_noise(frames, f_ids, transform_fn=None, filter_fn=None):
    # Evaluate on near-body OUTSIDE self_crop (X in [-0.6, 0.7], |Y|<=0.35, Z in [-1.8, 1.8]):
    # Metrics:
    #   n_4cm: pts/f in X[0.50, 1.00], |Y|<=1.0, Z in [0.04, 0.15)
    #   n_5cm: pts/f in X[0.50, 1.00], |Y|<=1.0, Z in [0.05, 0.15)
    #   n_65cm: pts/f in X[0.50, 1.00], |Y|<=1.0, Z in [0.065, 0.15)
    #   n_ff: pts/f in FrontFoot (X 0.60..0.95, |Y|<=0.40, (X>=0.70 or |Y|>=0.35), Z 0.065..0.40)
    c4, c5, c65, cff = [], [], [], []
    for i in f_ids:
        fr = frames[i]
        B = fr['B'].copy()
        r = fr['r'].copy()
        if transform_fn is not None:
            B, r = transform_fn(fr)
        in_self = (B[:,0] >= -0.60) & (B[:,0] <= 0.70) & (np.abs(B[:,1]) <= 0.35) & (B[:,2] >= -1.8) & (B[:,2] <= 1.8)
        keep = ~in_self
        if filter_fn is not None:
            keep &= filter_fn(fr, B, r)
        Bk = B[keep]
        m_xy = (Bk[:,0] >= 0.50) & (Bk[:,0] <= 1.00) & (np.abs(Bk[:,1]) <= 1.0)
        c4.append(int((m_xy & (Bk[:,2] >= 0.04) & (Bk[:,2] < 0.15)).sum()))
        c5.append(int((m_xy & (Bk[:,2] >= 0.05) & (Bk[:,2] < 0.15)).sum()))
        c65.append(int((m_xy & (Bk[:,2] >= 0.065) & (Bk[:,2] < 0.15)).sum()))
        m_ff = (Bk[:,0] >= 0.60) & (Bk[:,0] <= 0.95) & (np.abs(Bk[:,1]) <= 0.40) & ((Bk[:,0] >= 0.70) | (np.abs(Bk[:,1]) >= 0.35)) & (Bk[:,2] >= 0.065) & (Bk[:,2] < 0.40)
        cff.append(int(m_ff.sum()))
    return np.mean(c4), np.mean(c5), np.mean(c65), np.mean(cff)

def eval_real_obstacle_recall(frames, f_ids, transform_fn=None, filter_fn=None):
    # On APS005 frames 0..10 (where a real object/person is right in front at X 0.70..1.35, |Y|<=0.60, Z 0.10..1.50):
    tot_base, tot_kept = 0, 0
    low_base, low_kept = 0, 0 # low obstacle Z in [0.08, 0.30]
    for i in f_ids:
        fr = frames[i]
        B0 = fr['B']
        in_self0 = (B0[:,0] >= -0.60) & (B0[:,0] <= 0.70) & (np.abs(B0[:,1]) <= 0.35) & (B0[:,2] >= -1.8) & (B0[:,2] <= 1.8)
        obs = (~in_self0) & (B0[:,0] >= 0.70) & (B0[:,0] <= 1.35) & (np.abs(B0[:,1]) <= 0.60) & (B0[:,2] >= 0.10) & (B0[:,2] <= 1.50)
        low_obs = (~in_self0) & (B0[:,0] >= 0.70) & (B0[:,0] <= 1.35) & (np.abs(B0[:,1]) <= 0.60) & (B0[:,2] >= 0.10) & (B0[:,2] <= 0.30)
        B = B0.copy(); r = fr['r'].copy()
        if transform_fn is not None:
            B, r = transform_fn(fr)
        keep = np.ones(len(B), dtype=bool)
        if filter_fn is not None:
            keep = filter_fn(fr, B, r)
        tot_base += int(obs.sum()); tot_kept += int((obs & keep).sum())
        low_base += int(low_obs.sum()); low_kept += int((low_obs & keep).sum())
    return (100.0 * tot_kept / max(tot_base, 1), 100.0 * low_kept / max(low_base, 1))

# Load both cars
orig23, Tf23, f23 = load_car("/home/qing/work/aps023-005-front-noise-20261228/data/aps023_front.npz")
orig05, Tf05, f05 = load_car("/home/qing/work/aps023-005-front-noise-20261228/data/aps005_front.npz")

p23 = fit_floor(f23, orig23, range(25))
p05 = fit_floor(f05, orig05, range(18, 25))
print(f"APS023 floor fit: z0={p23[2]*1000:+.1f}mm, pitch={np.degrees(p23[0]):+.2f}°, roll={np.degrees(p23[1]):+.2f}°")
print(f"APS005 floor fit (quiet f18..24): z0={p05[2]*1000:+.1f}mm, pitch={np.degrees(p05[0]):+.2f}°, roll={np.degrees(p05[1]):+.2f}°")

# Estimate per-channel range bias (r_err_med in meters) on near-field floor (r < 1.15m) after removing rigid floor tilt/z0
def est_ch_bias(frames, orig, p, f_ids):
    Bs = np.concatenate([frames[i]['B'] for i in f_ids])
    rs = np.concatenate([frames[i]['r'] for i in f_ids])
    chs = np.concatenate([frames[i]['ch'] for i in f_ids])
    U = Bs - orig
    U_hat = U / np.maximum(rs[:, None], 1e-6)
    den = p[0]*U_hat[:,0] + p[1]*U_hat[:,1] - U_hat[:,2]
    t_exp = (orig[2] - p[0]*orig[0] - p[1]*orig[1] - p[2]) / np.where(den > 0.25, den, np.nan)
    err = t_exp - rs
    bias = np.zeros(96)
    for ch in range(24):
        m = (chs == ch) & (den > 0.35) & (Bs[:,2] > -0.06) & (Bs[:,2] < 0.12) & (np.abs(Bs[:,1]) < 1.0)
        if m.sum() >= 30:
            bias[ch] = float(np.nanmedian(err[m]))
    return bias

b23 = est_ch_bias(f23, orig23, p23, range(25))
b05 = est_ch_bias(f05, orig05, p05, range(18, 25))
print("\nPer-channel near-field range bias (mm) for ch 0..19:")
print("  ch :", " ".join(f"{c:5d}" for c in range(20)))
print("  023:", " ".join(f"{b23[c]*1000:+5.1f}" for c in range(20)))
print("  005:", " ".join(f"{b05[c]*1000:+5.1f}" for c in range(20)))

# Define candidate strategies
def make_rigid_fix(p):
    def fn(fr):
        B = fr['B'].copy()
        B[:, 2] -= (p[0]*B[:,0] + p[1]*B[:,1] + p[2])
        return B, fr['r']
    return fn

def make_rigid_plus_ch_bias(orig, p, bias):
    def fn(fr):
        U = fr['B'] - orig
        r = fr['r']
        U_hat = U / np.maximum(r[:, None], 1e-6)
        # Apply per-channel range correction only for near-field r < 1.2m (tapered 1.0..1.3m)
        w = np.clip((1.3 - r) / 0.3, 0.0, 1.0)
        dr = np.maximum(0.0, bias[fr['ch']]) * w
        B = orig + U_hat * (r + dr)[:, None]
        B[:, 2] -= (p[0]*B[:,0] + p[1]*B[:,1] + p[2])
        return B, r + dr
    return fn

strategies = [
    ("0. Baseline (current live)", None, None, None, None),
    ("1. Driver min_distance=0.55m only", None, lambda fr,B,r: r >= 0.55, None, lambda fr,B,r: r >= 0.55),
    ("2. Extrinsic Z/pitch/roll recalibration only", make_rigid_fix(p23), None, make_rigid_fix(p05), None),
    ("3. Extrinsic recalib + per-ch near-field r_bias fix", make_rigid_plus_ch_bias(orig23, p23, b23), None, make_rigid_plus_ch_bias(orig05, p05, b05), None),
    ("4. Channel gate: drop ch<=7 when Z<0.08m (no recalib)", None, lambda fr,B,r: ~((fr['ch']<=7)&(B[:,2]<0.08)), None, lambda fr,B,r: ~((fr['ch']<=7)&(B[:,2]<0.08))),
    ("5. Near-body floor guard: drop r<1.1m & Z<0.065m (no recalib)", None, lambda fr,B,r: ~((r<1.1)&(B[:,2]<0.065)), None, lambda fr,B,r: ~((r<1.1)&(B[:,2]<0.065))),
    ("6. Extrinsic recalib + drop ch<=7 when r<1.05m & Z<0.055m", make_rigid_fix(p23), lambda fr,B,r: ~((fr['ch']<=7)&(r<1.05)&(B[:,2]<0.055)), make_rigid_fix(p05), lambda fr,B,r: ~((fr['ch']<=7)&(r<1.05)&(B[:,2]<0.055))),
    ("7. Extrinsic recalib + r_bias fix + drop r<1.05m & Z<0.045m", make_rigid_plus_ch_bias(orig23, p23, b23), lambda fr,B,r: ~((r<1.05)&(B[:,2]<0.045)), make_rigid_plus_ch_bias(orig05, p05, b05), lambda fr,B,r: ~((r<1.05)&(B[:,2]<0.045))),
]

print("\n" + "="*118)
print(f"{'Strategy':58s} | {'023 >=4c':>8s} {'023 >=6.5':>9s} {'023 FF':>6s} | {'005 >=4c':>8s} {'005 >=6.5':>9s} {'005 FF':>6s} | {'ObsRec':>6s} {'LowRec':>6s}")
print("-"*118)
for name, t23, fl23, t05, fl05 in strategies:
    a4, a5, a65, aff = eval_noise(f23, range(25), t23, fl23)
    b4, b5, b65, bff = eval_noise(f05, range(18, 25), t05, fl05)
    orec, lrec = eval_real_obstacle_recall(f05, range(0, 10), t05, fl05)
    print(f"{name:58s} | {a4:8.1f} {a65:9.2f} {aff:6.2f} | {b4:8.1f} {b65:9.2f} {bff:6.2f} | {orec:5.1f}% {lrec:5.1f}%")
