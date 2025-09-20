import torch


def randpos_gen(mean, std, batch=4, frames=64, keypoints=104):
    rand_pose = torch.randn((batch, frames, keypoints))
    rand_pose = torch.mul(rand_pose, std)
    rand_pose = torch.add(rand_pose, mean)
    return rand_pose



# mean = torch.ones(104)
# std = torch.ones(104)
# print(torch.mean(randpos_gen(mean, std)))

