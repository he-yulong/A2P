"""
wrap your 2D A2P -> out: poses2d.npy [T, J, 2]
"""
import numpy as np, argparse

# from your_2d_a2p_module import infer_2d

ap = argparse.ArgumentParser()
ap.add_argument("--audio", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--fps", type=int, default=24)
args = ap.parse_args()

poses2d = infer_2d(args.audio, fps=args.fps)  # (T, J, 2) in its source order
assert poses2d.ndim == 3 and poses2d.shape[-1] == 2, poses2d.shape
np.save(args.out, poses2d.astype("float32"))
print("saved:", args.out, poses2d.shape)
