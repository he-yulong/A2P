# A2P/evaluation.py
import numpy as np


def compute_pck(pred, gt, alpha=0.2):
    '''
    :param pred: predicted keypoints on NxMxK where N is number of samples, M is of shape 2, corresponding to X,Y and K is the number of keypoints to be evaluated on
    :param gt:  similarly
    :param alpha: parameters controlling the scale of the region around the image multiplied by the max(H,W) of the person in the image. We follow https://www.cs.cmu.edu/~deva/papers/pose_pami.pdf and set it to 0.1
    :return: mean prediction score
    '''
    pck_radius = compute_pck_radius(gt, alpha)  # (N, K)
    # Distances per keypoint
    dists = np.linalg.norm(np.transpose(gt - pred, [0, 2, 1]), axis=2)  # (N, K)
    keypoint_overlap = (dists <= pck_radius)  # (N, K) boolean
    return np.mean(keypoint_overlap)  # scalar mean over N and K


def compute_pck_radius(gt, alpha):
    """
    gt: (N, 2, K)
    """
    width = np.max(gt[:, 0, :], axis=1) - np.min(gt[:, 0, :], axis=1)  # (N,)
    height = np.max(gt[:, 1, :], axis=1) - np.min(gt[:, 1, :], axis=1)  # (N,)
    max_axis = np.maximum(width, height)  # (N,)
    K = gt.shape[2]
    max_axis_per_keypoint = np.tile(max_axis[:, None], (1, K))  # (N, K)
    return max_axis_per_keypoint * alpha
