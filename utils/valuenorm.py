
import numpy as np

import torch
import torch.nn as nn


class ValueNorm(nn.Module):
    """ Normalize a vector of observations - across the first norm_axes dimensions"""
    '''
    ValueNorm 是一个价值函数的在线归一化模块，核心作用是：动态跟踪回报（returns）的均值和方差，并在训练时让 Critic 的输出始终处于一个稳定的数值范围。
    它的设计合理，运行机制涉及**指数移动平均（EMA）和偏置校正（Debiasing）**两个关键点。下面逐步拆解
    
    这个是手动预制的归一化的方式，还有一种是根据训练学习的归一化方式：PopArt
    '''

    def __init__(self, input_shape, norm_axes=1, beta=0.99999, per_element_update=False, epsilon=1e-5, device=torch.device("cpu")):
        super(ValueNorm, self).__init__()

        # todo 以下超参数的作用
        self.input_shape = input_shape
        self.norm_axes = norm_axes # 要做归一化的维度
        self.epsilon = epsilon # 这个数值是为了防止除0
        self.beta = beta # 这个是用来确定每次更新新的权重时的比例
        self.per_element_update = per_element_update # 这个有点像类似根据输入的tensor batch size的多少来决定更新的权重，如果输入的size越大则更新的速度越快，模式的好处是：如果一次更新中看到了很多样本，会相应地更新更多，使得统计量的更新与样本量成正比。
        self.tpdv = dict(dtype=torch.float32, device=device) # 这个应该是类似tensor指定设备的类，todo 估计还带着移动到指定设备时将数据类型转换为float32的作用

        self.running_mean = nn.Parameter(torch.zeros(input_shape), requires_grad=False).to(**self.tpdv) # 回报的均值
        self.running_mean_sq = nn.Parameter(torch.zeros(input_shape), requires_grad=False).to(**self.tpdv) # 回报平方的均值
        # 为啥需要这个，因为在running_mean_var中是会返回当前累积的均值、回报平方的均值
        # 但是一开始的时候由于按比例权重更新的关系，这个值时很小的，会导致计算被严重低估
        # 所以这个时候需要一个补偿值，也就是debiasing_term
        # 这个debiasing_term一开始也是很小，除以running_mean就可以将running_mean拉回到一个比较正常的比例
        # 具体看markdown
        self.debiasing_term = nn.Parameter(torch.tensor(0.0), requires_grad=False).to(**self.tpdv) # 偏置校正项 
        
        self.reset_parameters()

    def reset_parameters(self):
        self.running_mean.zero_()
        self.running_mean_sq.zero_()
        self.debiasing_term.zero_()

    def running_mean_var(self):
        # clamp 操作基本就是为了防止除0
        debiased_mean = self.running_mean / self.debiasing_term.clamp(min=self.epsilon)
        debiased_mean_sq = self.running_mean_sq / self.debiasing_term.clamp(min=self.epsilon)
        debiased_var = (debiased_mean_sq - debiased_mean ** 2).clamp(min=1e-2)
        return debiased_mean, debiased_var

    @torch.no_grad()
    def update(self, input_vector):
        '''
        
    
        '''
        if type(input_vector) == np.ndarray:
            input_vector = torch.from_numpy(input_vector)
        input_vector = input_vector.to(**self.tpdv)

        batch_mean = input_vector.mean(dim=tuple(range(self.norm_axes))) # 计算输入tensor的均值
        batch_sq_mean = (input_vector ** 2).mean(dim=tuple(range(self.norm_axes))) # 计算输入tensor的均值平方

        if self.per_element_update:
            batch_size = np.prod(input_vector.size()[:self.norm_axes])
            weight = self.beta ** batch_size
        else:
            weight = self.beta

        # 这里是将新的均值、均值平方、偏置校正项更新到最新的记录中，按照权重进行融合
        self.running_mean.mul_(weight).add_(batch_mean * (1.0 - weight))
        self.running_mean_sq.mul_(weight).add_(batch_sq_mean * (1.0 - weight))
        self.debiasing_term.mul_(weight).add_(1.0 * (1.0 - weight))

    def normalize(self, input_vector):
        # Make sure input is float32
        if type(input_vector) == np.ndarray:
            input_vector = torch.from_numpy(input_vector)
        input_vector = input_vector.to(**self.tpdv)

        mean, var = self.running_mean_var() # 获取目前累计的均值和方差
        # 利用公式减去均值除以方差，将输入归一化为均值为0，方差为1的标准分布
        out = (input_vector - mean[(None,) * self.norm_axes]) / torch.sqrt(var)[(None,) * self.norm_axes]
        
        return out

    def denormalize(self, input_vector):
        """ Transform normalized data back into original distribution """
        if type(input_vector) == np.ndarray:
            input_vector = torch.from_numpy(input_vector)
        input_vector = input_vector.to(**self.tpdv)

        mean, var = self.running_mean_var() # 获取目前累计的均值和方差
        # 将输入的tensor从均值为0，方差为1的标准分布还原回原始的分布，todo 据说在计算GAE 时与原始奖励匹配（r + γV(s') 中的 V 必须是原始尺度）
        out = input_vector * torch.sqrt(var)[(None,) * self.norm_axes] + mean[(None,) * self.norm_axes]
        
        out = out.cpu().numpy()
        
        return out
