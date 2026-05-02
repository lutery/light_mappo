import numpy as np
import math
import torch

def check(input):
    if type(input) == np.ndarray:
        return torch.from_numpy(input)
        
def get_gard_norm(it):
    sum_grad = 0
    for x in it:
        if x.grad is None:
            continue
        sum_grad += x.grad.norm() ** 2
    return math.sqrt(sum_grad)

def update_linear_schedule(optimizer, epoch, total_num_epochs, initial_lr):
    """Decreases the learning rate linearly"""
    # 初始学习率 - （初始学习率 * （当前训练轮数 / 总训练轮数））
    lr = initial_lr - (initial_lr * (epoch / float(total_num_epochs)))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

def huber_loss(e, d):
    '''
    平滑平均绝对误差，Smooth L1 Loss
    :param e: (torch.Tensor) error term
    :param d: (float) delta threshold
    :return: (torch.Tensor) Huber loss

    当误差较小时（$|e| \le \delta$）：表现为 MSE（$e^2/2$）。
    优点：函数曲线平滑，梯度随误差减小而减小，收敛更精细。
    当误差较大时（$|e| > \delta$）：表现为 MAE 的变体（$\delta(|e| - \0.5\delta)$）。
    优点：梯度固定为常数 $\delta$，不再随误差增大而增大。这能防止梯度爆炸，让模型对异常值（Outliers）不敏感。
    '''
    # e 是误差 (error)，通常是 预测值 - 真实值
    # d 是阈值 (delta)，代码中通常设为 10.0 或 5.0
    a = (abs(e) <= d).float() # a: 掩码，标记“小误差”区域 (|e| <= d) bool tensor。等价于1矩阵
    b = (e > d).float() # # b: 掩码，标记“大误差”区域。 bool tensor 等价于1矩阵 这里可能有bug，因为如果是 -10，但是不大于d，会导致这个大误差被忽视，需要改为：(abs(e) > d).float() 或 b = 1.0 - a
    # a*e**2/2 ：均方误差项，仅在“小误差”区域生效，通过a矩阵屏蔽大误差区域。
    # b*d*(abs(e)-d/2) ：绝对误差项，仅在“大误差”区域生效，通过b矩阵屏蔽小误差区域 todo 这个公式是？
    return a*e**2/2 + b*d*(abs(e)-d/2)

def mse_loss(e):
    return e**2/2

def get_shape_from_obs_space(obs_space):
    if obs_space.__class__.__name__ == 'Box':
        obs_shape = obs_space.shape
    elif obs_space.__class__.__name__ == 'list':
        obs_shape = obs_space
    else:
        raise NotImplementedError
    return obs_shape

def get_shape_from_act_space(act_space):
    if act_space.__class__.__name__ == 'Discrete':
        act_shape = 1
    elif act_space.__class__.__name__ == "MultiDiscrete":
        act_shape = act_space.shape
    elif act_space.__class__.__name__ == "Box":
        act_shape = act_space.shape[0]
    elif act_space.__class__.__name__ == "MultiBinary":
        act_shape = act_space.shape[0]
    else:  # agar
        act_shape = act_space[0].shape[0] + 1  
    return act_shape


def tile_images(img_nhwc):
    """
    Tile N images into one big PxQ image
    (P,Q) are chosen to be as close as possible, and if N
    is square, then P=Q.
    input: img_nhwc, list or array of images, ndim=4 once turned into array
        n = batch index, h = height, w = width, c = channel
    returns:
        bigim_HWc, ndarray with ndim=3
    """
    img_nhwc = np.asarray(img_nhwc)
    N, h, w, c = img_nhwc.shape
    H = int(np.ceil(np.sqrt(N)))
    W = int(np.ceil(float(N)/H))
    img_nhwc = np.array(list(img_nhwc) + [img_nhwc[0]*0 for _ in range(N, H*W)])
    img_HWhwc = img_nhwc.reshape(H, W, h, w, c)
    img_HhWwc = img_HWhwc.transpose(0, 2, 1, 3, 4)
    img_Hh_Ww_c = img_HhWwc.reshape(H*h, W*w, c)
    return img_Hh_Ww_c