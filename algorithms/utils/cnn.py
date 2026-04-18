import torch.nn as nn
from .util import init

"""CNN Modules and utils."""

class Flatten(nn.Module):
    def forward(self, x):
        return x.view(x.size(0), -1)


class CNNLayer(nn.Module):
    def __init__(self, obs_shape, hidden_size, use_orthogonal, use_ReLU, kernel_size=3, stride=1):
        '''
        CNN层，输入是一个图像，输出是一个特征向量。卷积层的参数包括卷积核的大小、步长、是否使用ReLU激活函数、是否使用正交初始化等。
        :param obs_shape: (tuple) observation space shape.
        :param hidden_size: (int) hidden size of the output feature vector.
        :param use_orthogonal: (bool) whether to use orthogonal initialization.
        :param use_ReLU: (bool) whether to use ReLU activation function.
        :param kernel_size: (int) size of the convolutional kernel.
        :param stride: (int) stride of the convolution.
        '''
        super(CNNLayer, self).__init__()

        active_func = [nn.Tanh(), nn.ReLU()][use_ReLU] # 利用boolean值选择激活函数，因为False对应0，True对应1，所以可以直接用布尔值作为索引来选择激活函数。
        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][use_orthogonal] # 同样利用boolean值选择初始化方法。
        gain = nn.init.calculate_gain(['tanh', 'relu'][use_ReLU]) # 计算激活函数的增益值，tanh和relu对应不同的增益值，这里根据use_ReLU的值选择对应的增益值。

        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain=gain)

        input_channel = obs_shape[0]
        input_width = obs_shape[1]
        input_height = obs_shape[2]

        self.cnn = nn.Sequential(
            init_(nn.Conv2d(in_channels=input_channel,
                            out_channels=hidden_size // 2,
                            kernel_size=kernel_size,
                            stride=stride)
                  ),
            active_func,
            Flatten(),
            init_(nn.Linear(hidden_size // 2 * (input_width - kernel_size + stride) * (input_height - kernel_size + stride),
                            hidden_size)
                  ),
            active_func,
            init_(nn.Linear(hidden_size, hidden_size)), active_func)

    def forward(self, x):
        x = x / 255.0 # 输入的图像数据通常是0-255的整数值，将其归一化到0-1之间可以提高训练的稳定性和效率。
        x = self.cnn(x)
        return x


class CNNBase(nn.Module):
    def __init__(self, args, obs_shape):
        super(CNNBase, self).__init__()

        self._use_orthogonal = args.use_orthogonal
        self._use_ReLU = args.use_ReLU
        self.hidden_size = args.hidden_size

        self.cnn = CNNLayer(obs_shape, self.hidden_size, self._use_orthogonal, self._use_ReLU)

    def forward(self, x):
        x = self.cnn(x)
        return x
