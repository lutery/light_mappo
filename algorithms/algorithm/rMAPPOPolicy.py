"""
# @Time    : 2021/7/1 6:53 下午
# @Author  : hezhiqiang01
# @Email   : hezhiqiang01@baidu.com
# @File    : rMAPPOPolicy.py
"""

import torch
from algorithms.algorithm.r_actor_critic import R_Actor, R_Critic
from utils.util import update_linear_schedule


class RMAPPOPolicy:
    """
    MAPPO Policy  class. Wraps actor and critic networks to compute actions and value function predictions.
    当前的Policy类是一个包装类，包含了actor和critic网络，并提供了接口来计算动作和价值函数预测。它还包含了学习率衰减的方法。

    :param args: (argparse.Namespace) arguments containing relevant model and policy information.
    :param obs_space: (gym.Space) observation space.
    :param cent_obs_space: (gym.Space) value function input space (centralized input for MAPPO, decentralized for IPPO).
    :param action_space: (gym.Space) action space.
    :param device: (torch.device) specifies the device to run on (cpu/gpu).
    """

    def __init__(self, args, obs_space, cent_obs_space, act_space, device=torch.device("cpu")):
        self.device = device
        self.lr = args.lr
        self.critic_lr = args.critic_lr
        self.opti_eps = args.opti_eps
        self.weight_decay = args.weight_decay

        self.obs_space = obs_space
        self.share_obs_space = cent_obs_space
        self.act_space = act_space

        self.actor = R_Actor(args, self.obs_space, self.act_space, self.device)
        self.critic = R_Critic(args, self.share_obs_space, self.device)

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(),
                                                lr=self.lr, eps=self.opti_eps,
                                                weight_decay=self.weight_decay)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(),
                                                 lr=self.critic_lr,
                                                 eps=self.opti_eps,
                                                 weight_decay=self.weight_decay)

    def lr_decay(self, episode, episodes):
        """
        Decay the actor and critic learning rates.
        :param episode: (int) current training episode. 当前的训练轮数
        :param episodes: (int) total number of training episodes. 总训练轮数
        """
        # 这里面的公式可以替换为pytorch的自带的吧？
        update_linear_schedule(self.actor_optimizer, episode, episodes, self.lr)
        update_linear_schedule(self.critic_optimizer, episode, episodes, self.critic_lr)

    def get_actions(self, cent_obs, obs, rnn_states_actor, rnn_states_critic, masks, available_actions=None,
                    deterministic=False):
        """
        Compute actions and value function predictions for the given inputs.
        :param cent_obs (np.ndarray): centralized input to the critic. todo 这个cent_obs是啥状态？ 这个大概率和obs一致，只是分开使用
        :param obs (np.ndarray): local agent inputs to the actor. 环境观察
        :param rnn_states_actor: (np.ndarray) if actor is RNN, RNN states for actor. 动作网络的隐藏状态
        :param rnn_states_critic: (np.ndarray) if critic is RNN, RNN states for critic. 值函数网络的隐藏状态
        :param masks: (np.ndarray) denotes points at which RNN states should be reset. todo 这个mask是啥？应该是用来标记哪些状态需要重置RNN的隐藏状态的吧？
        :param available_actions: (np.ndarray) denotes which actions are available to agent
                                  (if None, all actions available) todo 这个是做什么的？
        :param deterministic: (bool) whether the action should be mode of distribution or should be sampled. 用来决定动作的采样还是取最大概率的动作。

        :return values: (torch.Tensor) value function predictions. 预测的值函数值
        :return actions: (torch.Tensor) actions to take. 要执行的动作
        :return action_log_probs: (torch.Tensor) log probabilities of chosen actions. 选择的动作的log概率
        :return rnn_states_actor: (torch.Tensor) updated actor network RNN states. 更新后的动作网络的RNN状态
        :return rnn_states_critic: (torch.Tensor) updated critic network RNN states. 更新后的值函数网络的RNN状态
        """
        # 根据状态预测动作以及更新动作网络的RNN状态
        actions, action_log_probs, rnn_states_actor = self.actor(obs,
                                                                 rnn_states_actor,
                                                                 masks,
                                                                 available_actions,
                                                                 deterministic)

        # 根据状态预测值函数值以及更新值函数网络的RNN状态
        values, rnn_states_critic = self.critic(cent_obs, rnn_states_critic, masks)

        # 返回预测的价值、返回预测的动作以及对应的log概率，以及更新后的动作网络的RNN状态和更新后的值函数网络的RNN状态
        return values, actions, action_log_probs, rnn_states_actor, rnn_states_critic

    def get_values(self, cent_obs, rnn_states_critic, masks):
        """
        Get value function predictions.
        :param cent_obs (np.ndarray): centralized input to the critic.
        :param rnn_states_critic: (np.ndarray) if critic is RNN, RNN states for critic.
        :param masks: (np.ndarray) denotes points at which RNN states should be reset.

        :return values: (torch.Tensor) value function predictions.
        """
        values, _ = self.critic(cent_obs, rnn_states_critic, masks)
        return values

    def evaluate_actions(self, cent_obs, obs, rnn_states_actor, rnn_states_critic, action, masks,
                         available_actions=None, active_masks=None):
        """
        Get action logprobs / entropy and value function predictions for actor update.
        :param cent_obs (np.ndarray): centralized input to the critic. 评价网络特有的共享obs，汇聚所有agent的obs
        :param obs (np.ndarray): local agent inputs to the actor. 每个动作预测网络独立的输入obs
        :param rnn_states_actor: (np.ndarray) if actor is RNN, RNN states for actor.
        :param rnn_states_critic: (np.ndarray) if critic is RNN, RNN states for critic.
        :param action: (np.ndarray) actions whose log probabilites and entropy to compute.
        :param masks: (np.ndarray) denotes points at which RNN states should be reset.
        :param available_actions: (np.ndarray) denotes which actions are available to agent
                                  (if None, all actions available)
        :param active_masks: (torch.Tensor) denotes whether an agent is active or dead.

        :return values: (torch.Tensor) value function predictions.
        :return action_log_probs: (torch.Tensor) log probabilities of the input actions.
        :return dist_entropy: (torch.Tensor) action distribution entropy for the given inputs.
        """
        # 首先根据输入的状态和动作预测动作的log概率以及动作分布的熵。这个函数主要用于在训练过程中评估智能体选择的动作的log概率和动作分布的熵，以便进行策略优化。
        action_log_probs, dist_entropy = self.actor.evaluate_actions(obs,
                                                                     rnn_states_actor,
                                                                     action,
                                                                     masks,
                                                                     available_actions,
                                                                     active_masks)

        # 评价网络根据输入的状态预测值函数值。这个函数主要用于在训练过程中评估智能体选择的动作的log概率和动作分布的熵，以便进行策略优化。
        # 评价的输入状态是所有的agent的状态汇聚，这样就可以全局得到一个值函数值了。这个值函数值是全局的，包含了所有agent的信息的，这样就可以更好地评估每个agent的动作对全局的影响了。
        values, _ = self.critic(cent_obs, rnn_states_critic, masks)
        # 返回预测的价值、输入动作的log概率以及动作分布的熵。这个函数主要用于在训练过程中评估智能体选择的动作的log概率和动作分布的熵，以便进行策略优化。
        return values, action_log_probs, dist_entropy

    def act(self, obs, rnn_states_actor, masks, available_actions=None, deterministic=False):
        """
        Compute actions using the given inputs.
        :param obs (np.ndarray): local agent inputs to the actor.
        :param rnn_states_actor: (np.ndarray) if actor is RNN, RNN states for actor.
        :param masks: (np.ndarray) denotes points at which RNN states should be reset.
        :param available_actions: (np.ndarray) denotes which actions are available to agent
                                  (if None, all actions available)
        :param deterministic: (bool) whether the action should be mode of distribution or should be sampled.
        """
        actions, _, rnn_states_actor = self.actor(obs, rnn_states_actor, masks, available_actions, deterministic)
        return actions, rnn_states_actor
