import json, sys
import numpy as np

def load_npz(path):
    d = np.load(path, allow_pickle=True)
    return d, json.loads(str(d['meta'])), json.loads(str(d['tfs']))

def to_base(a, T):
    P = np.stack([a['x'], a['y'], a['z']], 1).astype('f8')
    return P, P @ T[:3, :3].T + T[:3, 3]

def full_body_scan(name, path, frame_slice=None):
    print(f"\n{'='*78}\n  FULL 360° NEAR-BODY SCAN: {name} (frames={frame_slice})\n{'='*78}")
    d, meta, tfs = load_npz(path)
    T_f = np.array(meta['front_raw']['T'])
    orig = T_f[:3, 3]

    # Collect front_raw in frame_slice
    n_r = meta['front_raw']['n']
    f_ids = range(n_r) if frame_slice is None else range(frame_slice[0], frame_slice[1])
    nf = len(f_ids)
    Br, Pr, Ir, Chr, Elr, Azr, Fr = [], [], [], [], [], [], []
    for i in f_ids:
        a = d[f'front_raw_{i}']
        P, B = to_base(a, T_f)
        Br.append(B); Pr.append(P); Ir.append(a['intensity'])
        Chr.append(a['channel']); Elr.append(a['elevation']); Azr.append(a['azimuth'])
        Fr.append(np.full(len(a), i, dtype='i4'))
    Br = np.concatenate(Br); Pr = np.concatenate(Pr); Ir = np.concatenate(Ir)
    Chr = np.concatenate(Chr); Elr = np.concatenate(Elr); Azr = np.concatenate(Azr); Fr = np.concatenate(Fr)
    rr = np.linalg.norm(Pr, axis=1)

    # Exact self-crop box from vehicle_info:
    # min_x = -0.492, max_x = 0.686 (with margin? earlier we saw min X=0.7003, min +Y=0.3503, max -Y=-0.3505!)
    # So self_crop box is X: [-0.50, 0.70], Y: [-0.35, 0.35], Z: [0.0, 1.7638] (or similar)!
    in_self = (Br[:,0] >= -0.50) & (Br[:,0] <= 0.70) & (np.abs(Br[:,1]) <= 0.35) & (Br[:,2] >= 0.0) & (Br[:,2] <= 1.77)

    # Check 4 distinct regions around the vehicle body (OUTSIDE self-crop):
    # R1: Low-Z near front/corners: X in [0.40, 1.00], |Y| <= 1.00, Z in [0.03, 0.15]
    # R2: Mid/High-Z very close to front face/corners: X in [0.40, 1.05], |Y| <= 0.60, Z in [0.15, 1.85]
    # R3: Behind front lidar (grazing sides/body): X in [-0.60, 0.60], |Y| in [0.35, 0.75], Z in [0.03, 1.85]
    # R4: Ultra-near sensor dome: r < 0.55m (both inside and outside self-crop)
    regions = [
        ("R1: Low-Z front/corner halo (X 0.40..1.00, |Y|<=1.0, Z 3..15cm, out_self)",
         (~in_self) & (Br[:,0]>=0.40) & (Br[:,0]<=1.00) & (np.abs(Br[:,1])<=1.00) & (Br[:,2]>=0.03) & (Br[:,2]<0.15)),
        ("R2: Mid/High-Z front/corner (X 0.40..1.05, |Y|<=0.60, Z 15..185cm, out_self)",
         (~in_self) & (Br[:,0]>=0.40) & (Br[:,0]<=1.05) & (np.abs(Br[:,1])<=0.60) & (Br[:,2]>=0.15) & (Br[:,2]<=1.85)),
        ("R3: Behind lidar / side graze (X -0.60..0.60, |Y| 0.35..0.75, Z 3..185cm, out_self)",
         (~in_self) & (Br[:,0]>=-0.60) & (Br[:,0]<0.60) & (np.abs(Br[:,1])>=0.35) & (np.abs(Br[:,1])<=0.75) & (Br[:,2]>=0.03) & (Br[:,2]<=1.85)),
        ("R4: Ultra-near dome r<0.55m (ALL, out_self)",
         (~in_self) & (rr < 0.55)),
        ("R5: Inside self-crop box (Z >= 3cm)",
         in_self & (Br[:,2] >= 0.03)),
    ]
    for title, m in regions:
        print(f"\n  >> {title}: {m.sum()/nf:.1f} pts/frame (total {m.sum()} in {nf}f)")
        if m.sum() == 0: continue
        Bm, rm, Im, Chm, Elm, Azm, Fm = Br[m], rr[m], Ir[m], Chr[m], Elr[m], Azr[m], Fr[m]
        print(f"     X:[{Bm[:,0].min()*100:.1f},{Bm[:,0].max()*100:.1f}]cm  Y:[{Bm[:,1].min()*100:.1f},{Bm[:,1].max()*100:.1f}]cm  Z:[{Bm[:,2].min()*100:.1f},{Bm[:,2].max()*100:.1f}]cm")
        print(f"     r:[{rm.min()*100:.1f},{rm.max()*100:.1f}]cm  I: med={np.median(Im):.0f} p10={np.percentile(Im,10):.0f} p90={np.percentile(Im,90):.0f}")
        cu, cc = np.unique(Chm, return_counts=True)
        top_ch = ", ".join(f"ch{u}({np.degrees(np.median(Elm[Chm==u])):.1f}°):{c/nf:.1f}/f" for u,c in sorted(zip(cu,cc), key=lambda x:-x[1])[:8])
        print(f"     Top channels: {top_ch}")
        # Check Z distribution percentiles
        print(f"     Z percentiles (cm): p10={np.percentile(Bm[:,2],10)*100:.2f}, p50={np.percentile(Bm[:,2],50)*100:.2f}, p90={np.percentile(Bm[:,2],90)*100:.2f}, p99={np.percentile(Bm[:,2],99)*100:.2f}, max={Bm[:,2].max()*100:.2f}")

    # Check if there are ANY points with X < 0.55 (behind sensor plane!)
    beh = (Br[:,0] < orig[0] - 0.01) & (Br[:,2] >= 0.03)
    print(f"\n  >> Behind sensor plane (X < {orig[0]-0.01:.3f}m, Z>=3cm): {beh.sum()/nf:.1f}/f (out_self: {(beh & ~in_self).sum()/nf:.1f}/f)")
    if (beh & ~in_self).sum() > 0:
        mb = beh & ~in_self
        print(f"     out_self behind: X:[{Br[mb,0].min()*100:.1f},{Br[mb,0].max()*100:.1f}] Y:[{Br[mb,1].min()*100:.1f},{Br[mb,1].max()*100:.1f}] Z:[{Br[mb,2].min()*100:.1f},{Br[mb,2].max()*100:.1f}] ch={np.unique(Chr[mb]).tolist()[:10]}")

if __name__ == '__main__':
    full_body_scan("APS023 (all 25f)", "/home/qing/work/aps023-005-front-noise-20261228/data/aps023_front.npz")
    full_body_scan("APS005 (quiet frames 17..24)", "/home/qing/work/aps023-005-front-noise-20261228/data/aps005_front.npz", (17, 25))
