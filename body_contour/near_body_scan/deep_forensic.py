import json, sys, collections
import numpy as np

def load_npz(path):
    d = np.load(path, allow_pickle=True)
    return d, json.loads(str(d['meta'])), json.loads(str(d['tfs']))

def to_base(a, T):
    P = np.stack([a['x'], a['y'], a['z']], 1).astype('f8')
    return P, P @ T[:3, :3].T + T[:3, 3]

def analyze_deep(name, path):
    print(f"\n{'#'*78}\n# DEEP FORENSIC: {name}\n{'#'*78}")
    d, meta, tfs = load_npz(path)
    T_f = np.array(meta['front_raw']['T'])
    orig = T_f[:3, 3]

    # 1. Cross-lidar floor comparison (top, left, right, front) at 1.2-3.0m
    print("\n--- 1. CROSS-LIDAR FLOOR PLANE COMPARISON (1.2-3.0m) ---")
    for k in ('front_raw', 'left_raw', 'right_raw', 'top_raw'):
        if k not in meta: continue
        Tk = np.array(meta[k]['T'])
        ok_pts = []
        for i in range(meta[k]['n']):
            _, B = to_base(d[f'{k}_{i}'], Tk)
            r = np.hypot(B[:,0] - Tk[0,3], B[:,1] - Tk[1,3])
            m = (r > 1.2) & (r < 3.0) & (np.abs(B[:,2]) < 0.08)
            ok_pts.append(B[m])
        B = np.concatenate(ok_pts)
        if len(B) < 50: continue
        p = np.zeros(3); w = np.ones(len(B), dtype=bool)
        for _ in range(10):
            X = np.c_[B[w,:2], np.ones(w.sum())]
            p = np.linalg.lstsq(X, B[w,2], rcond=None)[0]
            w = np.abs(B[:,2] - (p[0]*B[:,0] + p[1]*B[:,1] + p[2])) < 0.015
        print(f"  {k:10s}: z0={p[2]*1000:+6.1f} mm, pitch_x={np.degrees(p[0]):+5.2f}°, roll_y={np.degrees(p[1]):+5.2f}°, z_at_(1.0,0)={(p[0]*1.0+p[2])*1000:+6.1f} mm (n={w.sum()})")

    # 2. Load all front_raw frames and inspect by channel (ch 0..15) near floor & body
    n_r = meta['front_raw']['n']
    Br_l, Pr_l, Ir_l, Chr_l, Elr_l, Azr_l, Fr_l = [], [], [], [], [], [], []
    for i in range(n_r):
        a = d[f'front_raw_{i}']
        P, B = to_base(a, T_f)
        Br_l.append(B); Pr_l.append(P); Ir_l.append(a['intensity'])
        Chr_l.append(a['channel']); Elr_l.append(a['elevation']); Azr_l.append(a['azimuth'])
        Fr_l.append(np.full(len(a), i, dtype='i4'))
    Br = np.concatenate(Br_l); Pr = np.concatenate(Pr_l); Ir = np.concatenate(Ir_l)
    Chr = np.concatenate(Chr_l); Elr = np.concatenate(Elr_l); Azr = np.concatenate(Azr_l)
    Fr = np.concatenate(Fr_l)
    rr = np.linalg.norm(Pr, axis=1)

    # Fit true floor from front_raw 1.2-3.0m
    r_xy = np.hypot(Br[:,0] - orig[0], Br[:,1] - orig[1])
    fl_seed = (r_xy > 1.2) & (r_xy < 3.0) & (np.abs(Br[:,2]) < 0.08)
    p = np.zeros(3); w = fl_seed.copy()
    for _ in range(10):
        p = np.linalg.lstsq(np.c_[Br[w,:2], np.ones(w.sum())], Br[w,2], rcond=None)[0]
        w = fl_seed & (np.abs(Br[:,2] - (p[0]*Br[:,0] + p[1]*Br[:,1] + p[2])) < 0.015)

    # Compute expected ray-floor range t_exp
    U = Br - orig
    U_hat = U / np.maximum(rr[:, None], 1e-6)
    den = p[0]*U_hat[:,0] + p[1]*U_hat[:,1] - U_hat[:,2]
    t_exp = (orig[2] - p[0]*orig[0] - p[1]*orig[1] - p[2]) / np.where(den > 0.05, den, np.nan)
    r_err_mm = (t_exp - rr) * 1000.0

    # Per-channel analysis of downward-pointing floor-hitting beams (az near +-180 deg, i.e., pointing downward in base_link: U_hat[:,2] < -0.5)
    print("\n--- 2. PER-CHANNEL NEAR-BODY FLOOR/GRAZING PROFILE (front_raw, U_hat_z < -0.5, |Y|<1.0m, Z<0.30m) ---")
    down = (U_hat[:,2] < -0.5) & (np.abs(Br[:,1]) < 1.0) & (Br[:,2] > -0.10) & (Br[:,2] < 0.30)
    print("  ch | el_deg | pts/f | X_med  | r_med  | Z_med  | Z_p90  | Z_max  | r_err_med | r_err_p90 | I_med | pct(Z>=4cm) | pct(Z>=6.5cm)")
    for ch in range(20):
        m = down & (Chr == ch)
        if m.sum() < 20: continue
        print(f"  {ch:2d} | {np.degrees(np.median(Elr[m])):6.2f} | {m.sum()/n_r:5.1f} | {np.median(Br[m,0])*100:5.1f}c | {np.median(rr[m])*100:5.1f}c | {np.median(Br[m,2])*1000:+6.1f} | {np.percentile(Br[m,2],90)*1000:+6.1f} | {Br[m,2].max()*1000:+6.1f} | {np.nanmedian(r_err_mm[m]):+9.1f} | {np.nanpercentile(r_err_mm[m],90):+9.1f} | {np.median(Ir[m]):5.0f} | {100*(Br[m,2]>=0.04).mean():10.1f}% | {100*(Br[m,2]>=0.065).mean():11.1f}%")

    # 3. Inspect ALL MID/HIGH-Z (Z >= 0.15m) near-body points OUTSIDE self-crop in front_self AND front_raw!
    body_box = [-0.50, 0.70, -0.35, 0.35, 0.0, 1.77]
    in_body_r = (Br[:,0] >= -0.50) & (Br[:,0] <= 0.70) & (np.abs(Br[:,1]) <= 0.35) & (Br[:,2] >= 0.0) & (Br[:,2] <= 1.77)

    print("\n--- 3. MID/HIGH-Z (Z >= 0.15m) NEAR-BODY POINTS IN front_raw (X in [-0.2, 1.4], |Y|<0.8, outside body) ---")
    if name == 'APS005':
        # Check quiet frames 17..24 vs all frames!
        f_mask = (Fr >= 17)
        print("  (APS005: restricting to quieter frames 17..24 to separate static noise from moving person/cart)")
        nf_sub = 8
    else:
        f_mask = np.ones(len(Fr), dtype=bool)
        nf_sub = n_r

    mh = f_mask & (~in_body_r) & (Br[:,0] >= -0.2) & (Br[:,0] <= 1.4) & (np.abs(Br[:,1]) <= 0.8) & (Br[:,2] >= 0.15) & (Br[:,2] <= 1.85)
    print(f"  Total pts: {mh.sum()} over {nf_sub} frames ({mh.sum()/nf_sub:.2f}/frame)")
    if mh.sum() > 0:
        if mh.sum() <= 80:
            print("  ALL individual points (f, X, Y, Z cm | r cm | I | ch | el° | az°):")
            for idx in np.nonzero(mh)[0]:
                print(f"    f={Fr[idx]:2d} X={Br[idx,0]*100:5.1f} Y={Br[idx,1]*100:+6.1f} Z={Br[idx,2]*100:5.1f} | r={rr[idx]*100:5.1f} | I={Ir[idx]:3d} | ch={Chr[idx]:2d} | el={np.degrees(Elr[idx]):+5.1f} | az={np.degrees(Azr[idx]):+6.1f}")
        else:
            vox = np.floor(Br[mh] * 10).astype(int)
            u, inv, cnt = np.unique(vox, axis=0, return_inverse=True, return_counts=True)
            print("  Top 15 10cm voxels in Z>=15cm (quiet frames):")
            for idx in np.argsort(-cnt)[:15]:
                v = u[idx]; sel = (inv == idx)
                print(f"    X[{v[0]*10:4d},{(v[0]+1)*10:4d}) Y[{v[1]*10:4d},{(v[1]+1)*10:4d}) Z[{v[2]*10:3d},{(v[2]+1)*10:3d}) | {cnt[idx]/nf_sub:5.1f}/f | r={np.median(rr[mh][sel])*100:5.1f}cm | I={np.median(Ir[mh][sel]):3.0f} | ch={np.median(Chr[mh][sel]):.0f} | el={np.degrees(np.median(Elr[mh][sel])):+5.1f}°")

    # 4. Check front_raw -> front_self -> front_mirror -> front_sync survival of near-body Z>=4cm noise!
    print("\n--- 4. PIPELINE STAGE COMPARISON (front_raw -> front_self -> front_mirror -> front_sync) ---")
    # Specifically focus on the near-body low-Z halo (X in [0.50, 0.90], |Y| < 0.80, Z in [0.04, 0.20], outside body)
    # AND near-body high-Z halo (X in [0.50, 1.20], |Y| < 0.60, Z >= 0.20, outside body)
    for st in ('front_raw', 'front_self', 'front_mirror', 'front_sync'):
        if st not in meta: continue
        Ts = np.array(meta[st]['T']); ns = meta[st]['n']
        low_c, low65_c, high_c = [], [], []
        for i in range(ns):
            _, B = to_base(d[f'{st}_{i}'], Ts)
            inb = (B[:,0] >= -0.50) & (B[:,0] <= 0.70) & (np.abs(B[:,1]) <= 0.35) & (B[:,2] >= 0.0) & (B[:,2] <= 1.77)
            m_low = (~inb) & (B[:,0] >= 0.50) & (B[:,0] <= 0.90) & (np.abs(B[:,1]) < 0.80) & (B[:,2] >= 0.04) & (B[:,2] < 0.20)
            m_l65 = (~inb) & (B[:,0] >= 0.50) & (B[:,0] <= 0.90) & (np.abs(B[:,1]) < 0.80) & (B[:,2] >= 0.065) & (B[:,2] < 0.20)
            m_hi  = (~inb) & (B[:,0] >= 0.50) & (B[:,0] <= 1.20) & (np.abs(B[:,1]) < 0.60) & (B[:,2] >= 0.20) & (B[:,2] < 1.80)
            low_c.append(int(m_low.sum())); low65_c.append(int(m_l65.sum())); high_c.append(int(m_hi.sum()))
        print(f"  {st:12s} (n={ns:2d}): low(Z 4..20cm) med={np.median(low_c):5.1f} [{min(low_c)}..{max(low_c)}] | low(Z 6.5..20cm) med={np.median(low65_c):4.1f} [{min(low65_c)}..{max(low65_c)}] | high(Z>=20cm) med={np.median(high_c):5.1f} [{min(high_c)}..{max(high_c)}]")

    # 5. Check r_sensor < 0.50m (very close to sensor dome — lens dust / bezel / cross-talk / min_distance=0.20m)
    print("\n--- 5. ULTRA-NEAR SENSOR DOME POINTS (r_sensor < 0.55m in front_raw, ALL Z) ---")
    un = (rr < 0.55)
    print(f"  r < 0.55m: {un.sum()/n_r:.1f}/f | r < 0.35m: {(rr < 0.35).sum()/n_r:.1f}/f | r < 0.25m: {(rr < 0.25).sum()/n_r:.1f}/f")
    if un.sum() > 0:
        # outside body?
        un_out = un & (~in_body_r)
        print(f"  of which OUTSIDE body box: {un_out.sum()/n_r:.1f}/f")
        if un_out.sum() > 0 and un_out.sum() <= 60:
            for idx in np.nonzero(un_out)[0][:30]:
                print(f"    f={Fr[idx]:2d} X={Br[idx,0]*100:5.1f} Y={Br[idx,1]*100:+6.1f} Z={Br[idx,2]*100:5.1f} | r={rr[idx]*100:5.1f} | I={Ir[idx]:3d} | ch={Chr[idx]:2d} | el={np.degrees(Elr[idx]):+5.1f}")

if __name__ == '__main__':
    for arg in sys.argv[1:]:
        analyze_deep(*arg.split(':'))
