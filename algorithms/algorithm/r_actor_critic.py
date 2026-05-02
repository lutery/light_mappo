"""
# @Time    : 2021/7/1 6:53 下午
# @Author  : hezhiqiang01
# @Email   : hezhiqiang01@baidu.com
# @File    : r_actor_critic.py
"""

import torch
import torch.nn as nn
from algorithms.utils.util import init, check
from algorithms.utils.cnn import CNNBase
from algorithms.utils.mlp import MLPBase
from algorithms.utils.rnn import RNNLayer
from algorithms.utils.act import ACTLayer
from algorithms.utils.popart import PopArt
from utils.util import get_shape_from_obs_space


class R_Actor(nn.Module):
    """
    Actor network class for MAPPO. Outputs actions given observations.
    动作网络类，输入是观察，输出是动作。
    :param args: (argparse.Namespace) arguments containing relevant model information.
    :param obs_space: (gym.Space) observation space.
    :param action_space: (gym.Space) action space.
    :param device: (torch.device) specifies the device to run on (cpu/gpu).
    """
    def __init__(self, args, obs_space, action_space, device=torch.device("cpu")):
        super(R_Actor, self).__init__()
        self.hidden_size = args.hidden_size

        self._gain = args.gain
        self._use_orthogonal = args.use_orthogonal
        self._use_policy_active_masks = args.use_policy_active_masks # todo 这个是在干啥？
        self._use_naive_recurrent_policy = args.use_naive_recurrent_policy
        self._use_recurrent_policy = args.use_recurrent_policy
        self._recurrent_N = args.recurrent_N
        self.tpdv = dict(dtype=torch.float32, device=device)

        obs_shape = get_shape_from_obs_space(obs_space)
        base = CNNBase if len(obs_shape) == 3 else MLPBase
        self.base = base(args, obs_shape) # 特征提取层是公共的，输入是观察，输出是一个特征向量。根据输入的观察空间的形状选择使用CNN还是MLP来提取特征。

        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            # 如果使用了循环神经网络，那么在特征提取层之后会有一个RNN层，用于处理时间序列数据。输入是特征向量，输出也是特征向量，但考虑了时间维度的信息。
            self.rnn = RNNLayer(self.hidden_size, self.hidden_size, self._recurrent_N, self._use_orthogonal)

        # 特征提取完了之后就是动作输出层了，输入是特征向量，输出是动作。根据动作空间的类型选择使用不同的输出层。
        self.act = ACTLayer(action_space, self.hidden_size, self._use_orthogonal, self._gain)

        self.to(device)

    def forward(self, obs, rnn_states, masks, available_actions=None, deterministic=False):
        """
        Compute actions from the given inputs.
        :param obs: (np.ndarray / torch.Tensor) observation inputs into network. 环境观察
        :param rnn_states: (np.ndarray / torch.Tensor) if RNN network, hidden states for RNN. RNN网络的隐藏状态
        :param masks: (np.ndarray / torch.Tensor) mask tensor denoting if hidden states should be reinitialized to zeros. 用于标记哪些状态需要重置RNN的隐藏状态
        :param available_actions: (np.ndarray / torch.Tensor) denotes which actions are available to agent
                                                              (if None, all actions available) todo 可用动作的标记
        :param deterministic: (bool) whether to sample from action distribution or return the mode. 是否使用确定性动作（取最大概率的动作）还是采样动作

        :return actions: (torch.Tensor) actions to take. 要执行的动作
        :return action_log_probs: (torch.Tensor) log probabilities of taken actions. 选择的动作的log概率
        :return rnn_states: (torch.Tensor) updated RNN hidden states. 更新后的RNN隐藏状态
        """
        obs = check(obs).to(**self.tpdv) # 将输入的观察转换为torch.Tensor，如果输入已经是torch.Tensor则直接返回，并将其移动到指定的设备上（cpu/gpu）。
        rnn_states = check(rnn_states).to(**self.tpdv) # 将RNN隐藏状态转换为torch.Tensor，如果输入已经是torch.Tensor则直接返回，并将其移动到指定的设备上（cpu/gpu）。
        masks = check(masks).to(**self.tpdv) # 将mask转换为torch.Tensor，如果输入已经是torch.Tensor则直接返回，并将其移动到指定的设备上（cpu/gpu）。
        if available_actions is not None:
            available_actions = check(available_actions).to(**self.tpdv) # 将可用动作标记转换为torch.Tensor，如果输入已经是torch.Tensor则直接返回，并将其移动到指定的设备上（cpu/gpu）。

        actor_features = self.base(obs) # 先通过特征提取层提取特征，输入是观察，输出是一个特征向量。 shape 是（batch_size, hidden_size）

        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            actor_features, rnn_states = self.rnn(actor_features, rnn_states, masks)

        # 根据提取的特征通过动作输出层得到动作的分布，然后根据是否使用确定性动作来选择动作，最后计算选择的动作的log概率，并把它们返回。动作的形状是（batch_size, action_dim），log概率的形状是（batch_size, 1）。对于离散动作来说，action_dim就是离散动作的维度；对于连续动作来说，action_dim就是连续动作的维度；对于混合动作来说，action_dim就是连续动作和离散动作的维度之和。
        actions, action_log_probs = self.act(actor_features, available_actions, deterministic)

        # 返回预测的动作以及对应的log概率，动作的形状是（batch_size, action_dim），log概率的形状是（batch_size, 1）。对于离散动作来说，action_dim就是离散动作的维度；对于连续动作来说，action_dim就是连续动作的维度；对于混合动作来说，action_dim就是连续动作和离散动作的维度之和。
        # rnn_states 是更新后的RNN隐藏状态，形状是（batch_size, num_layers, hidden_size），其中num_layers是RNN的层数，hidden_size是RNN隐藏状态的维度。
        return actions, action_log_probs, rnn_states

    def evaluate_actions(self, obs, rnn_states, action, masks, available_actions=None, active_masks=None):
        """
        Compute log probability and entropy of given actions.
        :param obs: (torch.Tensor) observation inputs into network. 动作网络的obs
        :param action: (torch.Tensor) actions whose entropy and log probability to evaluate. 真实环境交互选择的动作
        :param rnn_states: (torch.Tensor) if RNN network, hidden states for RNN. 如果有RNN网络则需要传入RNN网络的状态
        :param masks: (torch.Tensor) mask tensor denoting if hidden states should be reinitialized to zeros. 用来标识第step步时游戏是否结束，用来重置RNN状态
        :param available_actions: (torch.Tensor) denotes which actions are available to agent 这个应该是每个Agent来说可用的动作有哪些，用于限制智能体能够选择的动作，避免选择不合理的动作
                                                              (if None, all actions available) todo 这个动作从哪里来的
        :param active_masks: (torch.Tensor) denotes whether an agent is active or dead. 用来标识第step步时智能体是否还活着 todo 和mask的差别

        :return action_log_probs: (torch.Tensor) log probabilities of the input actions.
        :return dist_entropy: (torch.Tensor) action distribution entropy for the given inputs.
        """
        # 确认并转换训练数据的类型
        obs = check(obs).to(**self.tpdv)
        rnn_states = check(rnn_states).to(**self.tpdv)
        action = check(action).to(**self.tpdv)
        masks = check(masks).to(**self.tpdv)
        if available_actions is not None:
            available_actions = check(available_actions).to(**self.tpdv)

        if active_masks is not None:
            active_masks = check(active_masks).to(**self.tpdv)

        # 提取特征
        actor_features = self.base(obs)

        # 如果有循环神经网络，则结合历史状态提取状态特征
        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            actor_features, rnn_states = self.rnn(actor_features, rnn_states, masks)

        # 得到指定动作的log概率以及动作分布的熵。对于离散动作来说，action是一个整数，表示选择的离散动作的索引；
        # 对于连续动作来说，action是一个实数向量，表示选择的连续动作的值；对于混合动作来说，action是一个包含离散动作和连续动作的向量。
        # available_actions是一个布尔向量，表示每个动作是否可用；active_masks是一个布尔向量，表示每个智能体是否还活着。
        action_log_probs, dist_entropy = self.act.evaluate_actions(actor_features,
                                                                   action, available_actions,
                                                                   active_masks=
                                                                   active_masks if self._use_policy_active_masks
                                                                   else None)

        return action_log_probs, dist_entropy


class R_Critic(nn.Module):
    """
    Critic network class for MAPPO. Outputs value function predictions given centralized input (MAPPO) or
                            local observations (IPPO).
        值函数网络类，输入是集中式的观察，输出是值函数预测。
    :param args: (argparse.Namespace) arguments containing relevant model information. 包含相关模型信息的参数。
    :param cent_obs_space: (gym.Space) (centralized) observation space. 集中式观察空间。
    :param device: (torch.device) specifies the device to run on (cpu/gpu). 指定运行设备（cpu/gpu）。
    """
    def __init__(self, args, cent_obs_space, device=torch.device("cpu")):
        super(R_Critic, self).__init__()
        self.hidden_size = args.hidden_size
        self._use_orthogonal = args.use_orthogonal
        self._use_naive_recurrent_policy = args.use_naive_recurrent_policy
        self._use_recurrent_policy = args.use_recurrent_policy
        self._recurrent_N = args.recurrent_N
        self._use_popart = args.use_popart
        self.tpdv = dict(dtype=torch.float32, device=device)
        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][self._use_orthogonal]

        # 这里基本和动作网络一样，都是先特征提取层，然后是RNN层，最后是输出层。不同的是输入是集中式的观察，输出是值函数预测。
        cent_obs_shape = get_shape_from_obs_space(cent_obs_space)
        base = CNNBase if len(cent_obs_shape) == 3 else MLPBase
        self.base = base(args, cent_obs_shape)

        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            self.rnn = RNNLayer(self.hidden_size, self.hidden_size, self._recurrent_N, self._use_orthogonal)

        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0))

        if self._use_popart:
            # todo 这个PopArt是干啥的
            self.v_out = init_(PopArt(self.hidden_size, 1, device=device))
        else:
            self.v_out = init_(nn.Linear(self.hidden_size, 1))

        self.to(device)

    def forward(self, cent_obs, rnn_states, masks):
        """
        Compute actions from the given inputs.
        :param cent_obs: (np.ndarray / torch.Tensor) observation inputs into network.
        :param rnn_states: (np.ndarray / torch.Tensor) if RNN network, hidden states for RNN.
        :param masks: (np.ndarray / torch.Tensor) mask tensor denoting if RNN states should be reinitialized to zeros.

        :return values: (torch.Tensor) value function predictions.
        :return rnn_states: (torch.Tensor) updated RNN hidden states.
        """
        cent_obs = check(cent_obs).to(**self.tpdv)
        rnn_states = check(rnn_states).to(**self.tpdv)
        masks = check(masks).to(**self.tpdv)

        critic_features = self.base(cent_obs) # 先通过特征提取层提取特征，输入是集中式的观察，输出是一个特征向量。 shape 是（batch_size, hidden_size）
        if self._use_naive_recurrent_policy or self._use_recurrent_policy:
            # 如果使用了循环神经网络，那么在特征提取层之后会有一个RNN层，用于处理时间序列数据。输入是特征向量，输出也是特征向量，但考虑了时间维度的信息。
            critic_features, rnn_states = self.rnn(critic_features, rnn_states, masks)
        values = self.v_out(critic_features) # 预测值函数值，输入是特征向量，输出是一个标量，即值函数的预测值。 shape 是（batch_size, 1）

        # 根据状态预测值函数值以及更新值函数网络的RNN状态
        return values, rnn_states
