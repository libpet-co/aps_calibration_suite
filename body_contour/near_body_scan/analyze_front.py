import json, sys
import numpy as np

def load_npz(path):
    d = np.load(path, allow_pickle=True)
    meta = json.loads(str(d['meta']))
    tfs = json.loads(str(d['tfs']))
    states = json.loads(str(d['states']))
    return d, meta, tfs, states

def to_base(a, T):
    P = np.stack([a['x'], a['y'], a['z']], 1).astype('f8')
    B = P @ T[:3, :3].T + T[:3, 3]
    return P, B

def analyze_car(name, path):
    print(f"\n==================== {name} ({path}) ====================")
    d, meta, tfs, states = load_npz(path)
    if states:
        print("Latest proximity_stop state:", states[-1][1][:400])
    T_front = np.array(meta['front_raw']['T'])
    print(f"front_raw frame={meta['front_raw']['frame']} -> root={meta['front_raw']['root']}")
    print(f"front_raw origin in base_link: ({T_front[0,3]:.4f}, {T_front[1,3]:.4f}, {T_front[2,3]:.4f})")
    print(f"front_raw fields: {meta['front_raw']['fields']}")
    for k in ('front_raw', 'front_self', 'front_mirror', 'front_sync'):
        if k in meta:
            print(f"  {k}: n={meta[k]['n']}, frame={meta[k]['frame']}, raw_counts[:3]={meta[k]['counts'][:3]}")

    # Vehicle footprint from launch params:
    # front_overhang=0.386, wheel_base=0.3 -> max_x = 0.686 (self-crop often ~0.70)
    # rear_overhang=0.492 -> min_x = -0.492
    # wheel_tread=0.445, left/right_overhang=0.113 -> max_y = 0.3355, min_y = -0.3355 (self-crop often +/-0.35)
    # vehicle_height = 1.7638

    # Stack all frames of front_raw, front_self, front_mirror, front_sync
    for stage in ('front_raw', 'front_self', 'front_mirror', 'front_sync'):
        if stage not in meta:
            continue
        T = np.array(meta[stage]['T'])
        n = meta[stage]['n']
        Bs, Ps, Is, Chs, Azs, Els, Ds, Rts, Fs = [], [], [], [], [], [], [], [], []
        for i in range(n):
            a = d[f'{stage}_{i}']
            P, B = to_base(a, T)
            Bs.append(B); Ps.append(P)
            Fs.append(np.full(len(a), i, dtype='i4'))
            if 'intensity' in a.dtype.names: Is.append(a['intensity'])
            if 'channel' in a.dtype.names: Chs.append(a['channel'])
            if 'azimuth' in a.dtype.names: Azs.append(a['azimuth'])
            if 'elevation' in a.dtype.names: Els.append(a['elevation'])
            if 'distance' in a.dtype.names: Ds.append(a['distance'])
            if 'return_type' in a.dtype.names: Rts.append(a['return_type'])
        B = np.concatenate(Bs)
        P = np.concatenate(Ps)
        F = np.concatenate(Fs)
        # Filter near body: within 1.5m of vehicle center, above ground (z >= 0.05)
        # Exclude strict inside body? No, show both inside and outside!
        r_sensor = np.linalg.norm(P, axis=1) if meta[stage]['frame'] != 'base_link' else np.linalg.norm(B - T_front[:3,3], axis=1)
        near = (B[:,0] > -0.6) & (B[:,0] < 1.8) & (np.abs(B[:,1]) < 1.2) & (B[:,2] >= 0.05) & (B[:,2] < 1.85)
        # Specifically outside self-box (x > 0.68 or |y| > 0.34 or x < -0.50) AND close to body (x < 1.4, |y| < 0.8)
        in_body = (B[:,0] >= -0.50) & (B[:,0] <= 0.70) & (np.abs(B[:,1]) <= 0.35) & (B[:,2] >= 0.0) & (B[:,2] <= 1.77)
        near_out = near & (~in_body) & (B[:,0] < 1.4) & (np.abs(B[:,1]) < 0.8)
        front_zone = (B[:,0] >= 0.60) & (B[:,0] <= 1.35) & (np.abs(B[:,1]) <= 0.50) & (B[:,2] >= 0.065) & (B[:,2] <= 1.764) & (~in_body)
        side_zone = (B[:,0] >= -0.45) & (B[:,0] <= 0.70) & (np.abs(B[:,1]) >= 0.35) & (np.abs(B[:,1]) <= 0.60) & (B[:,2] >= 0.065) & (B[:,2] <= 1.764)
        print(f"\n  --- Stage: {stage} (n={n} frames) ---")
        print(f"    total pts/frame: {len(B)/n:.1f} | near(z>=5cm): {near.sum()/n:.1f} | in_body(z>=5cm): {(near&in_body).sum()/n:.1f} | near_out: {near_out.sum()/n:.1f}")
        print(f"    front_zone (x 0.60..1.35, |y|<=0.50, z>=6.5cm): {front_zone.sum()/n:.1f}/frame | side_zone (x -0.45..0.70, |y| 0.35..0.60, z>=6.5cm): {side_zone.sum()/n:.1f}/frame")

        if stage in ('front_raw', 'front_self', 'front_mirror'):
            # Spatial breakdown of near_out in 10cm x 10cm x 10cm voxels
            m = near_out
            if m.sum() > 0:
                Bm = B[m]
                Pm = P[m]
                rm = r_sensor[m]
                Im = np.concatenate(Is)[m] if Is else None
                Chm = np.concatenate(Chs)[m] if Chs else None
                Rtm = np.concatenate(Rts)[m] if Rts else None
                # Voxel grid 10cm
                vox = np.floor(Bm * 10).astype(int)
                uniq, inv, cnts = np.unique(vox, axis=0, return_inverse=True, return_counts=True)
                order = np.argsort(-cnts)
                print(f"    Top 15 near_out 10cm voxels (x,y,z cm | pts/frame | r_sens cm | inten med/p90 | ch_top | frame_hit_rate):")
                Fm = F[m]
                for idx in order[:15]:
                    v = uniq[idx]
                    sel = (inv == idx)
                    c_pf = cnts[idx] / n
                    if c_pf < 0.3:
                        break
                    f_rate = len(np.unique(Fm[sel])) / n
                    rmed = np.median(rm[sel]) * 100
                    istr = f"{np.median(Im[sel]):.0f}/{np.percentile(Im[sel],90):.0f}" if Im is not None else "-"
                    if Chm is not None:
                        ch_u, ch_c = np.unique(Chm[sel], return_counts=True)
                        ch_top = ",".join(f"{u}:{c/n:.1f}" for u, c in sorted(zip(ch_u, ch_c), key=lambda x: -x[1])[:3])
                    else:
                        ch_top = "-"
                    print(f"      X[{v[0]*10:4d},{(v[0]+1)*10:4d}) Y[{v[1]*10:4d},{(v[1]+1)*10:4d}) Z[{v[2]*10:3d},{(v[2]+1)*10:3d}) | {c_pf:5.1f}/f | r={rmed:5.1f}cm | I={istr:>7s} | f={f_rate*100:4.0f}% | ch={ch_top}")

    # Cross-check with left, right, top lidars in the same near_out region!
    print("\n  --- Cross-check with left/right/top lidars in front_zone & side_zone ---")
    for k in ('left_raw', 'right_raw', 'top_raw'):
        if k not in meta: continue
        T = np.array(meta[k]['T'])
        n = meta[k]['n']
        Bs = [to_base(d[f'{k}_{i}'], T)[1] for i in range(n)]
        B = np.concatenate(Bs)
        in_body = (B[:,0] >= -0.50) & (B[:,0] <= 0.70) & (np.abs(B[:,1]) <= 0.35) & (B[:,2] >= 0.0) & (B[:,2] <= 1.77)
        front_zone = (B[:,0] >= 0.60) & (B[:,0] <= 1.35) & (np.abs(B[:,1]) <= 0.50) & (B[:,2] >= 0.065) & (B[:,2] <= 1.764) & (~in_body)
        side_zone = (B[:,0] >= -0.45) & (B[:,0] <= 0.70) & (np.abs(B[:,1]) >= 0.35) & (np.abs(B[:,1]) <= 0.60) & (B[:,2] >= 0.065) & (B[:,2] <= 1.764)
        print(f"    {k} (n={n}): front_zone={front_zone.sum()/n:.1f}/frame, side_zone={side_zone.sum()/n:.1f}/frame")

if __name__ == '__main__':
    for arg in sys.argv[1:]:
        name, path = arg.split(':')
        analyze_car(name, path)
