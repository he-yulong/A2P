# a2v/kpt_bridge/dirvec_to_joints.py
import numpy as np
from DiffGesture.scripts.utils.data_utils_expressive import convert_dir_vec_to_pose

def dirvec_to_joints(dirvec_TJC, mean_dir_vec_flat):
    # dirvec_TJC: (T, 42, 3)
    # mean_dir_vec_flat: (126,) from load_mean_vectors(args)[1].ravel()
    mean = np.array(mean_dir_vec_flat, dtype=np.float32)
    dirvec_TJC = dirvec_TJC.reshape(dirvec_TJC.shape[0], -1)  # (T,126)
    dirvec_TJC = dirvec_TJC + mean[None, :]                    # un-normalize like your video code
    joints = convert_dir_vec_to_pose(dirvec_TJC)               # -> (T, Joints, 3) absolute joints
    return joints                                              # e.g., (34, 21?, 3) depending on impl
