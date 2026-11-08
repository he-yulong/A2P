# a2v/scripts/viz3d.py
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# Define skeleton edges (pairs of joint indices).
# ⚠️ Adjust this list to your dataset's joint order!
# Example: if J=21 or 25, check DiffGesture's `dir_vec_pairs` or your joint definition.
EDGES = [
    (0,1), (0,2), (0,3), (0,4),  # head/eyes/ears
    (5,7), (7,9),                 # left arm
    (6,8), (8,10),                # right arm
    (11,13), (13,15),             # left leg
    (12,14), (14,16),             # right leg
    (5,6), (11,12), (5,11), (6,12) # torso
]

def viz3d(joints3d, out_path="skeleton3d.mp4", elev=20, azim=-60):
    """
    joints3d: np.ndarray (T, J, 3)
    out_path: output video (mp4 or gif)
    """
    import matplotlib.animation as animation

    T, J, _ = joints3d.shape
    fig = plt.figure(figsize=(5,5))
    ax = fig.add_subplot(111, projection="3d")
    ax.view_init(elev=elev, azim=azim)

    def update(frame):
        ax.cla()
        pts = joints3d[frame]
        ax.scatter(pts[:,0], pts[:,1], pts[:,2], c="r", s=20)
        for (i,j) in EDGES:
            if i < J and j < J:
                ax.plot([pts[i,0], pts[j,0]],
                        [pts[i,1], pts[j,1]],
                        [pts[i,2], pts[j,2]], "b-")
        ax.set_xlim(-1,1); ax.set_ylim(-1,1); ax.set_zlim(-1,1)
        ax.set_title(f"Frame {frame+1}/{T}")

    ani = animation.FuncAnimation(fig, update, frames=T, interval=1000/15, repeat=False)
    ani.save(out_path, fps=15, dpi=120)
    plt.close(fig)
    print(f"[OK] saved {out_path}")

if __name__ == "__main__":
    data = np.load("./joints3d.npy")  # change path
    viz3d(data, out_path="./joints3d.mp4")
