# kpt_bridge/skeleton_maps.py
"""
joint index maps (DiffGesture->COCO17->DW)

You need index maps from each producer’s joint order to your internal order.
Two common cases:
- Your 2D A2P: if it already outputs COCO-17, map = identity.
- DiffGesture 3D: define DIFF_TO_COCO once and reuse everywhere.
"""

COCO17_NAMES = [
    "nose","left_eye","right_eye","left_ear","right_ear",
    "left_shoulder","right_shoulder","left_elbow","right_elbow",
    "left_wrist","right_wrist","left_hip","right_hip",
    "left_knee","right_knee","left_ankle","right_ankle"
]

# If your 2D A2P already outputs COCO17:
A2P2D_TO_COCO = list(range(17))

# >>> Fill this using YOUR DiffGesture joint names/order <<<
# Example only! Replace DIFF_NAMES with the real order from your code.
DIFF_NAMES = [
    # e.g., "pelvis","left_hip","right_hip","spine","neck","head",
    # "left_shoulder","left_elbow","left_wrist",
    # "right_shoulder","right_elbow","right_wrist",
    # "left_knee","left_ankle","right_knee","right_ankle",
    # "left_eye","right_eye","left_ear","right_ear","nose"
]

NAME_TO_COCO = {n:i for i,n in enumerate(COCO17_NAMES)}

def build_index_map(src_names, target_names=COCO17_NAMES):
    t_index = {n:i for i,n in enumerate(target_names)}
    out = [-1]*len(target_names)
    for ti, tname in enumerate(target_names):
        # choose best source alias; you may need alias dict:
        aliases = {
            "pelvis":"mid_hip", "hip":"hip",
            "head":"nose",  # if only one head point, map to nose
        }
        key = tname
        if tname not in src_names and tname in aliases:
            key = aliases[tname]
        if key in src_names:
            out[ti] = src_names.index(key)
    return out

# Build once (after you fill DIFF_NAMES correctly):
DIFF_TO_COCO = build_index_map(DIFF_NAMES)
