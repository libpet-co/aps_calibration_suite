import json, sys, collections
import numpy as np

def load_npz(path):
    d = np.load(path, allow_pickle=True)
    return d, json.loads(str(d['meta'])), json.loads(str(d['tfs'])), json.loads(str(d['states']))

def to_base(a, T):
    P = np.stack([a['x'], a['y'], a['z']], 1).astype('f8')
    return P, P @ T[:3, :3].T + T[:3, 3]

def dist_to_box(B, box):
    # box = [xmin, xmax, ymin, ymax, zmin, zmax]
    dx = np.maximum(0.0, np.maximum(box[0] - B[:,0], B[:,0] - box[1]))
    dy = np.maximum(0.0, np.maximum(box[2] - B[:,1], B[:,1] - box[3]))
    dz = np.maximum(0.0, np.maximum(box[4] - B[:,2], B[:,2] - box[5]))
    return np.sqrt(dx*dx + dy*dy + dz*dz)

def analyze(name, path):
    print(f"\n{'='*78}\n  FORENSIC ANALYSIS: {name}\n{'='*78}")
    d, meta, tfs, states = load_npz(path)
    T_f = np.array(meta['front_raw']['T'])
    orig = T_f[:3, 3]
    # Check sensor orientation: where does +X, +Y, +Z of rslidar_airy_front point in base_link?
    print(f"Front sensor origin in base_link: X={orig[0]:.4f}, Y={orig[1]:.4f}, Z={orig[2]:.4f}")
    print(f"Front sensor axes in base_link: +Xs={np.round(T_f[:3,0],3)}, +Ys={np.round(T_f[:3,1],3)}, +Zs={np.round(T_f[:3,2],3)}")

    # 1. Infer exact self-crop box from front_self (points NOT present inside)
    n_s = meta['front_self']['n']
    Ts = np.array(meta['front_self']['T'])
    Bs_list, Is_list, Chs_list, Azs_list, Els_list, Ds_list, Rts_list, Fs_list = [], [], [], [], [], [], [], []
    for i in range(n_s):
        a = d[f'front_self_{i}']
        _, B = to_base(a, Ts)
        Bs_list.append(B)
        Fs_list.append(np.full(len(a), i, dtype='i4'))
        Is_list.append(a['intensity'])
        Chs_list.append(a['channel'])
        Azs_list.append(a['azimuth'])
        Els_list.append(a['elevation'])
        Ds_list.append(a['distance'])
        Rts_list.append(a['return_type'])
    Bs = np.concatenate(Bs_list)
    Fs = np.concatenate(Fs_list)
    Is = np.concatenate(Is_list)
    Chs = np.concatenate(Chs_list)
    Azs = np.concatenate(Azs_list)
    Els = np.concatenate(Els_list)
    Ds = np.concatenate(Ds_list)
    Rts = np.concatenate(Rts_list)

    # Also load front_raw (all 25 frames)
    n_r = meta['front_raw']['n']
    Br_list, Pr_list, Ir_list, Chr_list, Azr_list, Elr_list, Dr_list, Rtr_list, Fr_list = [], [], [], [], [], [], [], [], []
    for i in range(n_r):
        a = d[f'front_raw_{i}']
        P, B = to_base(a, T_f)
        Br_list.append(B); Pr_list.append(P)
        Fr_list.append(np.full(len(a), i, dtype='i4'))
        Ir_list.append(a['intensity']); Chr_list.append(a['channel'])
        Azr_list.append(a['azimuth']); Elr_list.append(a['elevation'])
        Dr_list.append(a['distance']); Rtr_list.append(a['return_type'])
    Br = np.concatenate(Br_list); Pr = np.concatenate(Pr_list)
    Fr = np.concatenate(Fr_list); Ir = np.concatenate(Ir_list)
    Chr = np.concatenate(Chr_list); Azr = np.concatenate(Azr_list)
    Elr = np.concatenate(Elr_list); Dr = np.concatenate(Dr_list); Rtr = np.concatenate(Rtr_list)

    # Check if scene was moving during the 25 frames (compare frame 0 vs frame 24 counts in front_raw)
    c_per_f = [((Fr == i) & (Br[:,0] > 0.6) & (Br[:,0] < 1.4) & (np.abs(Br[:,1]) < 0.8) & (Br[:,2] > 0.2)).sum() for i in range(n_r)]
    print(f"Front near-high (z>20cm) pts per frame (0..{n_r-1}): {c_per_f}")

    # Infer self-crop hole in Bs (where Br has points but Bs has 0)
    in_x = (Bs[:,0] > -0.6) & (Bs[:,0] < 0.9) & (np.abs(Bs[:,1]) < 0.5) & (Bs[:,2] > 0.05) & (Bs[:,2] < 1.7)
    print(f"In front_self near body (x -0.6..0.9, |y|<0.5, z 0.05..1.7): total {in_x.sum()/n_s:.1f}/f")
    # Find min positive x when |y|<0.30, z in [0.1, 1.5]
    m_front_face = (np.abs(Bs[:,1]) < 0.30) & (Bs[:,2] > 0.05) & (Bs[:,2] < 1.7) & (Bs[:,0] > 0.0)
    if m_front_face.sum() > 0:
        print(f"  front_self min X (|y|<0.30, z 0.05..1.7): {Bs[m_front_face, 0].min():.4f} m")
    m_left_face = (Bs[:,0] > -0.4) & (Bs[:,0] < 0.65) & (Bs[:,1] > 0.0) & (Bs[:,2] > 0.05) & (Bs[:,2] < 1.7)
    if m_left_face.sum() > 0:
        print(f"  front_self min +Y (x -0.4..0.65, z 0.05..1.7): {Bs[m_left_face, 1].min():.4f} m")
    m_right_face = (Bs[:,0] > -0.4) & (Bs[:,0] < 0.65) & (Bs[:,1] < 0.0) & (Bs[:,2] > 0.05) & (Bs[:,2] < 1.7)
    if m_right_face.sum() > 0:
        print(f"  front_self max -Y (x -0.4..0.65, z 0.05..1.7): {Bs[m_right_face, 1].max():.4f} m")

    # 2. FLOOR PLANE ANALYSIS (front_raw vs left/right/top)
    print("\n--- 2. FLOOR PLANE & NEAR-FIELD RANGE BIAS (front_raw) ---")
    # Fit floor from front_raw in ring r_xy in [1.2, 3.0], |z| < 0.10
    r_xy_f = np.hypot(Br[:,0] - orig[0], Br[:,1] - orig[1])
    fl_seed = (r_xy_f > 1.2) & (r_xy_f < 3.0) & (np.abs(Br[:,2]) < 0.08)
    if fl_seed.sum() > 100:
        p = np.zeros(3); w = fl_seed.copy()
        for _ in range(10):
            X = np.c_[Br[w, :2], np.ones(w.sum())]
            p = np.linalg.lstsq(X, Br[w, 2], rcond=None)[0]
            res = Br[:, 2] - (p[0]*Br[:,0] + p[1]*Br[:,1] + p[2])
            w = fl_seed & (np.abs(res) < 0.015)
        print(f"  Floor plane (1.2-3.0m): pitch_x={np.degrees(p[0]):+.2f} deg, roll_y={np.degrees(p[1]):+.2f} deg, z0={p[2]*1000:+.1f} mm (n={w.sum()})")
        # Now check Z distribution of floor-like points (z in [-0.08, +0.15]) vs horizontal distance from front lidar AND vs base_link X!
        print("  Floor Z (mm) & Range Bias (mm, +=reads short) vs X_base_link (for |Y|<1.0m, Z in [-80, +150]mm):")
        U = Br - orig
        r_meas = np.linalg.norm(U, axis=1)
        U_hat = U / np.maximum(r_meas[:, None], 1e-6)
        den = p[0]*U_hat[:,0] + p[1]*U_hat[:,1] - U_hat[:,2]
        t_exp = (orig[2] - p[0]*orig[0] - p[1]*orig[1] - p[2]) / np.where(np.abs(den) > 1e-4, den, 1e-4)
        range_err_mm = (t_exp - r_meas) * 1000.0
        for x0, x1 in [(0.4,0.55),(0.55,0.65),(0.65,0.75),(0.75,0.85),(0.85,0.95),(0.95,1.1),(1.1,1.3),(1.3,1.6),(1.6,2.2),(2.2,3.0)]:
            m = (Br[:,0] >= x0) & (Br[:,0] < x1) & (np.abs(Br[:,1]) < 1.0) & (Br[:,2] > -0.08) & (Br[:,2] < 0.15) & (den > 0.15)
            if m.sum() < 20: continue
            zm = Br[m, 2] * 1000
            em = range_err_mm[m]
            im = Ir[m]
            print(f"    X[{x0:.2f},{x1:.2f}) n={m.sum()/n_r:6.1f}/f | Z med={np.median(zm):+5.1f} p90={np.percentile(zm,90):+5.1f} p99={np.percentile(zm,99):+5.1f} max={zm.max():+5.1f} mm | r_err med={np.median(em):+5.1f} p90={np.percentile(em,90):+5.1f} mm | I med={np.median(im):4.0f}")

    # 3. CHECK ALL POINTS IN front_raw NEAR BODY (including INSIDE body AND outside!)
    print("\n--- 3. ALL POINTS IN front_raw NEAR BODY (r_sensor < 1.2m, Z > 0.05m) ---")
    # Build 10cm occupancy grid from left_raw + right_raw + top_raw to know which voxels have REAL objects
    other_vox = set()
    for k in ('left_raw', 'right_raw', 'top_raw'):
        if k not in meta: continue
        Tk = np.array(meta[k]['T'])
        for i in range(meta[k]['n']):
            _, Bk = to_base(d[f'{k}_{i}'], Tk)
            mk = (Bk[:,0] > -0.8) & (Bk[:,0] < 2.0) & (np.abs(Bk[:,1]) < 1.5) & (Bk[:,2] > 0.03) & (Bk[:,2] < 2.0)
            vk = np.floor(Bk[mk] * 10).astype(int)
            for v in np.unique(vk, axis=0):
                # Dilate by +/-1 voxel (10cm) for tolerance
                for dx in (-1,0,1):
                    for dy in (-1,0,1):
                        for dz in (-1,0,1):
                            other_vox.add((int(v[0]+dx), int(v[1]+dy), int(v[2]+dz)))

    # Inspect front_raw points in 3 categories:
    # A) Inside self-crop box (X in [-0.50, 0.70], |Y| <= 0.35, Z in [0.05, 1.77])
    # B) Outside self-crop box, near body (dist_to_body <= 0.60m, Z >= 0.05m), NOT seen by other lidars -> FRONT-ONLY NOISE!
    # C) Outside self-crop box, near body (dist_to_body <= 0.60m, Z >= 0.05m), ALSO seen by other lidars -> REAL OBJECT (or shared floor bias)
    body_box = [-0.50, 0.70, -0.35, 0.35, 0.0, 1.77]
    d_body_r = dist_to_box(Br, body_box)
    r_sens_r = np.linalg.norm(Pr, axis=1)

    # A) Inside body
    m_in = (d_body_r == 0.0) & (Br[:,2] >= 0.05)
    print(f"\n  [A] front_raw INSIDE body box (Z>=5cm): {m_in.sum()/n_r:.1f} pts/frame")
    if m_in.sum() > 0:
        vox = np.floor(Br[m_in] * 10).astype(int)
        u, inv, cnt = np.unique(vox, axis=0, return_inverse=True, return_counts=True)
        for idx in np.argsort(-cnt)[:12]:
            v = u[idx]; sel = (inv == idx)
            c_pf = cnt[idx] / n_r
            if c_pf < 0.2: break
            print(f"      X[{v[0]*10:4d},{(v[0]+1)*10:4d}) Y[{v[1]*10:4d},{(v[1]+1)*10:4d}) Z[{v[2]*10:3d},{(v[2]+1)*10:3d}) | {c_pf:5.1f}/f | r={np.median(r_sens_r[m_in][sel])*100:5.1f}cm | I={np.median(Ir[m_in][sel]):3.0f} | el={np.degrees(np.median(Elr[m_in][sel])):+5.1f}° | az={np.degrees(np.median(Azr[m_in][sel])):+6.1f}° | ch={np.median(Chr[m_in][sel]):.0f}")

    # B) Outside body in front_self (the points that ACTUALLY survive self_crop!), Z >= 0.04m, dist_to_body <= 0.65m
    d_body_s = dist_to_box(Bs, body_box)
    r_sens_s = np.linalg.norm(Bs - orig, axis=1)
    m_out = (d_body_s > 0.0) & (d_body_s <= 0.65) & (Bs[:,2] >= 0.04) & (Bs[:,2] <= 1.85)
    print(f"\n  [B] front_self OUTSIDE body (dist<=65cm, Z>=4cm): {m_out.sum()/n_s:.1f} pts/frame")
    if m_out.sum() > 0:
        Bm = Bs[m_out]; rm = r_sens_s[m_out]; Im = Is[m_out]; Chm = Chs[m_out]; Fm = Fs[m_out]
        Elm = Els[m_out]; Azm = Azs[m_out]; Rtm = Rts[m_out]
        vox = np.floor(Bm * 10).astype(int)
        u, inv, cnt = np.unique(vox, axis=0, return_inverse=True, return_counts=True)
        front_only_rows, shared_rows = [], []
        for idx in np.argsort(-cnt):
            v = u[idx]; sel = (inv == idx)
            c_pf = cnt[idx] / n_s
            if c_pf < 0.2: break
            seen_other = (int(v[0]), int(v[1]), int(v[2])) in other_vox
            f_rate = len(np.unique(Fm[sel])) / n_s
            row = (c_pf, v, np.median(rm[sel])*100, np.median(Im[sel]), np.percentile(Im[sel],90), f_rate*100,
                   np.median(Bm[sel,2])*100, np.max(Bm[sel,2])*100,
                   np.unique(Chm[sel], return_counts=True), np.unique(Rtm[sel]))
            if seen_other: shared_rows.append(row)
            else: front_only_rows.append(row)
        print(f"    -> FRONT-ONLY voxels (NOT seen by left/right/top within 10cm): {len(front_only_rows)} voxels, sum={sum(r[0] for r in front_only_rows):.1f}/f")
        for r in front_only_rows[:20]:
            c_pf, v, rmed, imed, ip90, fr, zmed, zmax, (cu, cc), rtu = r
            chs = ",".join(f"{a}:{b/n_s:.1f}" for a,b in sorted(zip(cu,cc), key=lambda x:-x[1])[:3])
            print(f"      X[{v[0]*10:4d},{(v[0]+1)*10:4d}) Y[{v[1]*10:4d},{(v[1]+1)*10:4d}) Z[{v[2]*10:3d},{(v[2]+1)*10:3d}) | {c_pf:5.1f}/f | z={zmed:4.1f}/{zmax:4.1f}cm | r={rmed:5.1f}cm | I={imed:3.0f}/{ip90:3.0f} | f={fr:3.0f}% | ch={chs} | rt={rtu.tolist()}")
        print(f"    -> SHARED voxels (also seen by left/right/top): {len(shared_rows)} voxels, sum={sum(r[0] for r in shared_rows):.1f}/f (top 8):")
        for r in shared_rows[:8]:
            c_pf, v, rmed, imed, ip90, fr, zmed, zmax, (cu, cc), rtu = r
            chs = ",".join(f"{a}:{b/n_s:.1f}" for a,b in sorted(zip(cu,cc), key=lambda x:-x[1])[:3])
            print(f"      X[{v[0]*10:4d},{(v[0]+1)*10:4d}) Y[{v[1]*10:4d},{(v[1]+1)*10:4d}) Z[{v[2]*10:3d},{(v[2]+1)*10:3d}) | {c_pf:5.1f}/f | z={zmed:4.1f}/{zmax:4.1f}cm | r={rmed:5.1f}cm | I={imed:3.0f}/{ip90:3.0f} | f={fr:3.0f}% | ch={chs}")

    # 4. Also check front_self Z >= 0.065m (above ground threshold) specifically in FrontFoot & FrontUpper & SideBand!
    print("\n--- 4. POINTS IN PROXIMITY GUARD ZONES (front_self) ---")
    ff = (Bs[:,0] >= 0.60) & (Bs[:,0] <= 1.35) & (np.abs(Bs[:,1]) <= 0.40) & (Bs[:,2] >= 0.065) & (Bs[:,2] < 0.62) & ((Bs[:,0] >= 0.70) | (np.abs(Bs[:,1]) >= 0.35))
    fu = (Bs[:,0] >= 0.70) & (Bs[:,0] <= 1.35) & (np.abs(Bs[:,1]) <= 0.40) & (Bs[:,2] >= 0.62) & (Bs[:,2] <= 1.764)
    sb = (Bs[:,0] >= -0.40) & (Bs[:,0] <= 0.60) & (np.abs(Bs[:,1]) >= 0.35) & (np.abs(Bs[:,1]) <= 0.40) & (Bs[:,2] >= 0.065) & (Bs[:,2] <= 0.40)
    print(f"  FrontFoot: {ff.sum()/n_s:.1f}/f | FrontUpper: {fu.sum()/n_s:.1f}/f | SideBand(lower): {sb.sum()/n_s:.1f}/f")
    if ff.sum() > 0:
        print(f"    FrontFoot X:[{Bs[ff,0].min():.3f},{Bs[ff,0].max():.3f}] Y:[{Bs[ff,1].min():.3f},{Bs[ff,1].max():.3f}] Z:[{Bs[ff,2].min():.3f},{Bs[ff,2].max():.3f}] I_med={np.median(Is[ff]):.0f}")
    if fu.sum() > 0:
        print(f"    FrontUpper X:[{Bs[fu,0].min():.3f},{Bs[fu,0].max():.3f}] Y:[{Bs[fu,1].min():.3f},{Bs[fu,1].max():.3f}] Z:[{Bs[fu,2].min():.3f},{Bs[fu,2].max():.3f}] I_med={np.median(Is[fu]):.0f}")

if __name__ == '__main__':
    for arg in sys.argv[1:]:
        analyze(*arg.split(':'))
