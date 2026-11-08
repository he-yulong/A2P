# a2v/kpt_bridge/project_3d.py
import numpy as np

def project_weak_persp(joints3d, left_sh=5, right_sh=6, pelvis_idx=None):
    # joints3d: (T, J, 3). choose indices that exist in your set.
    # center
    if pelvis_idx is not None:
        center = joints3d[..., pelvis_idx, :2].mean(axis=-2, keepdims=True)
    else:
        center = joints3d[..., [left_sh, right_sh], :2].mean(axis=-2, keepdims=True)
    xy = joints3d[..., :2] - center  # (T,J,2)

    # scale by shoulder width median
    sh = np.linalg.norm(joints3d[:, left_sh, :2] - joints3d[:, right_sh, :2], axis=-1)
    s = np.median(sh)
    s = s if s > 1e-6 else 1.0
    xy = xy / s
    return xy.astype(np.float32)     # (T,J,2)
