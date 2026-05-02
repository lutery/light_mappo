import torch
import torch.nn as nn
from .util import init

"""
Modify standard PyTorch distributions so they to make compatible with this codebase. 
"""

#
# Standardize distribution interfaces
#

# Categorical
class FixedCategorical(torch.distributions.Categorical):
    def sample(self):
        # 采样的话直接调用父类方法即可
        return super().sample().unsqueeze(-1)

    def log_probs(self, actions):
        # 这里传入的action shape is (batch_size, 1)，而父类的log_prob方法要求输入的action shape是（batch_size,）
        # 所以需要先把最后一个维度挤压掉，然后再调用父类的方法计算log概率。计算出来的log概率的shape是（batch_size,）
        # 然后再把它重新调整成（batch_size, 1）的形状，最后返回。
        return (
            super()
            .log_prob(actions.squeeze(-1))
            .view(actions.size(0), -1)
            .sum(-1) # 这里仅仅只是为了防御性编程，保证输出的log概率的shape是（batch_size, 1），即使输入的action的shape是（batch_size, K）也能正确计算出log概率。
            .unsqueeze(-1)
        )

    def mode(self):
        return self.probs.argmax(dim=-1, keepdim=True)


# Normal
class FixedNormal(torch.distributions.Normal):
    def log_probs(self, actions):
        # 这里具体看md文档
        return super().log_prob(actions).sum(-1, keepdim=True)

    def entrop(self):
        return super.entropy().sum(-1)

    def mode(self):
        return self.mean


# Bernoulli
class FixedBernoulli(torch.distributions.Bernoulli):
    def log_probs(self, actions):
        return super.log_prob(actions).view(actions.size(0), -1).sum(-1).unsqueeze(-1)

    def entropy(self):
        return super().entropy().sum(-1)

    def mode(self):
        return torch.gt(self.probs, 0.5).float()


class Categorical(nn.Module):
    # 针对离散动作的分布类，输入是特征向量，输出是一个离散动作的分布对象。输入的特征向量经过一个线性层得到动作的logits，然后返回一个FixedCategorical分布对象。

    def __init__(self, num_inputs, num_outputs, use_orthogonal=True, gain=0.01):
        super(Categorical, self).__init__()
        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][use_orthogonal]
        def init_(m): 
            return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain)

        self.linear = init_(nn.Linear(num_inputs, num_outputs))

    def forward(self, x, available_actions=None):
        x = self.linear(x) # 预测每一个动作的logits，logits是一个实数，表示这个动作被选择的倾向程度，logits越大，动作被选择的概率越大。
        if available_actions is not None: # 如果有限制可用动作的话，就把不可用动作的logits设置为一个很小的值，这样在计算概率的时候，这些动作的概率就会接近于0了。
            x[available_actions == 0] = -1e10
        return FixedCategorical(logits=x) # 返回一个离散动作的分布对象，这个对象可以用来采样动作，计算动作的log概率，计算动作的熵等等。


class DiagGaussian(nn.Module):
    '''
    这是一个根据输入的特征向量，输出一个高斯分布的类。输入的特征向量经过一个线性层得到动作的均值，然后通过一个AddBias层得到动作的标准差。最后返回一个FixedNormal分布对象。
    '''
    def __init__(self, num_inputs, num_outputs, use_orthogonal=True, gain=0.01):
        super(DiagGaussian, self).__init__()

        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][use_orthogonal]
        def init_(m): 
            return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain)

        self.fc_mean = init_(nn.Linear(num_inputs, num_outputs))
        self.logstd = AddBias(torch.zeros(num_outputs))

    def forward(self, x):
        action_mean = self.fc_mean(x) # 动作的均值依赖输入特征向量进行预测一个平均动作

        #  An ugly hack for my KFAC implementation.
        # 对于方差的计算，其独立于输入的特征，这就代表不管输入是什么，动作的方差都是一样的，这样就可以简化KFAC的计算了。这里的AddBias层就是为了实现这个功能的，它会给一个全零的输入加上一个偏置，这个偏置就是动作的log标准差。
        # 由内部的可学习参数来决定动作的标准差，这样就可以保证动作的标准差不依赖于输入的特征向量了。
        # 策略越来越成熟，方差会自动缩小（通过梯度下降），让动作越来越确定。这个"缩小"是全局的，不需要针对每个状态单独学
        zeros = torch.zeros(action_mean.size())
        if x.is_cuda:
            zeros = zeros.cuda()

        action_logstd = self.logstd(zeros)
        return FixedNormal(action_mean, action_logstd.exp())


class Bernoulli(nn.Module):
    def __init__(self, num_inputs, num_outputs, use_orthogonal=True, gain=0.01):
        super(Bernoulli, self).__init__()
        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][use_orthogonal]
        def init_(m): 
            return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain)
        
        self.linear = init_(nn.Linear(num_inputs, num_outputs))

    def forward(self, x):
        x = self.linear(x)
        return FixedBernoulli(logits=x)

class AddBias(nn.Module):
    def __init__(self, bias):
        super(AddBias, self).__init__()
        self._bias = nn.Parameter(bias.unsqueeze(1))

    def forward(self, x):
        if x.dim() == 2:
            bias = self._bias.t().view(1, -1)
        else:
            bias = self._bias.t().view(1, -1, 1, 1)

        return x + bias
