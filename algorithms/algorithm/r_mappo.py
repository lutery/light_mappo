"""
# @Time    : 2021/7/1 6:52 下午
# @Author  : hezhiqiang01
# @Email   : hezhiqiang01@baidu.com
# @File    : r_mappo.py
"""

import numpy as np
import torch
import torch.nn as nn
from utils.util import get_gard_norm, huber_loss, mse_loss
from utils.valuenorm import ValueNorm
from algorithms.utils.util import check


class RMAPPO():
    """
    Trainer class for MAPPO to update policies.
    针对MAPPO的训练类，用于更新策略。
    :param args: (argparse.Namespace) arguments containing relevant model, policy, and env information.
    :param policy: (R_MAPPO_Policy) policy to update.
    :param device: (torch.device) specifies the device to run on (cpu/gpu).
    """

    def __init__(self,
                 args,
                 policy,
                 device=torch.device("cpu")):

        self.device = device
        self.tpdv = dict(dtype=torch.float32, device=device)
        self.policy = policy

        self.clip_param = args.clip_param
        self.ppo_epoch = args.ppo_epoch # ppo训练的大轮次
        self.num_mini_batch = args.num_mini_batch # 每个训练的小batch训练了多少轮
        self.data_chunk_length = args.data_chunk_length
        self.value_loss_coef = args.value_loss_coef
        self.entropy_coef = args.entropy_coef
        self.max_grad_norm = args.max_grad_norm
        self.huber_delta = args.huber_delta

        self._use_recurrent_policy = args.use_recurrent_policy
        self._use_naive_recurrent = args.use_naive_recurrent_policy
        self._use_max_grad_norm = args.use_max_grad_norm
        self._use_clipped_value_loss = args.use_clipped_value_loss # 是否裁剪价值损失
        self._use_huber_loss = args.use_huber_loss # 是否使用 huber_loss,优势是用于在误差大时限制梯度幅度，防止模型崩溃
        self._use_popart = args.use_popart
        self._use_valuenorm = args.use_valuenorm
        self._use_value_active_masks = args.use_value_active_masks # 这个是决定对于损失计算来说，是否要屏蔽掉已经死亡的智能体的损失，避免被死亡智能体的损失拉低平均值
        self._use_policy_active_masks = args.use_policy_active_masks

        assert (self._use_popart and self._use_valuenorm) == False, (
            "self._use_popart and self._use_valuenorm can not be set True simultaneously")

        if self._use_popart:
            self.value_normalizer = self.policy.critic.v_out
        elif self._use_valuenorm:
            self.value_normalizer = ValueNorm(1, device=self.device)
        else:
            self.value_normalizer = None

    def cal_value_loss(self, values, value_preds_batch, return_batch, active_masks_batch):
        """
        Calculate value function loss.
        :param values: (torch.Tensor) value function predictions. 
        :param value_preds_batch: (torch.Tensor) "old" value  predictions from data batch (used for value clip loss)
        :param return_batch: (torch.Tensor) reward to go returns.
        :param active_masks_batch: (torch.Tensor) denotes if agent is active or dead at a given timesep.

        :return value_loss: (torch.Tensor) value function loss.
        """
        # 这里通过裁剪的方式，避免新的预测价值和旧的价值偏差过大
        value_pred_clipped = value_preds_batch + (values - value_preds_batch).clamp(-self.clip_param,
                                                                                    self.clip_param)
        if self._use_popart or self._use_valuenorm: # 是否使用了模型归一化或者者值函数归一化，如果使用了，后续计算都要添加上归一化，统一计算
            self.value_normalizer.update(return_batch)
            error_clipped = self.value_normalizer.normalize(return_batch) - value_pred_clipped # 计算回报和裁剪预测的误差
            error_original = self.value_normalizer.normalize(return_batch) - values # 计算回报和原始预测的误差
        else:
            error_clipped = return_batch - value_pred_clipped # 同上只是没有归一化
            error_original = return_batch - values # 同上只是没有归一化

        # 计算损失
        if self._use_huber_loss:
            value_loss_clipped = huber_loss(error_clipped, self.huber_delta)
            value_loss_original = huber_loss(error_original, self.huber_delta)
        else:
            value_loss_clipped = mse_loss(error_clipped)
            value_loss_original = mse_loss(error_original)

        # 裁剪损失
        if self._use_clipped_value_loss:
            value_loss = torch.max(value_loss_original, value_loss_clipped)
        else:
            value_loss = value_loss_original

        if self._use_value_active_masks:
            value_loss = (value_loss * active_masks_batch).sum() / active_masks_batch.sum()
        else:
            value_loss = value_loss.mean()

        return value_loss

    def ppo_update(self, sample, update_actor=True):
        """
        Update actor and critic networks. ppo训练的算法
        :param sample: (Tuple) contains data batch with which to update networks.
        :update_actor: (bool) whether to update actor network.

        :return value_loss: (torch.Tensor) value function loss.
        :return critic_grad_norm: (torch.Tensor) gradient norm from critic up9date.
        ;return policy_loss: (torch.Tensor) actor(policy) loss value.
        :return dist_entropy: (torch.Tensor) action entropies.
        :return actor_grad_norm: (torch.Tensor) gradient norm from actor update.
        :return imp_weights: (torch.Tensor) importance sampling weights.
        """
        # 从sample解压出本轮训练的采集的数据
        # todo active_masks_batch事怎么来的
        share_obs_batch, obs_batch, rnn_states_batch, rnn_states_critic_batch, actions_batch, \
        value_preds_batch, return_batch, masks_batch, active_masks_batch, old_action_log_probs_batch, \
        adv_targ, available_actions_batch = sample

        # 校验并转换训练数据
        old_action_log_probs_batch = check(old_action_log_probs_batch).to(**self.tpdv)
        adv_targ = check(adv_targ).to(**self.tpdv)
        value_preds_batch = check(value_preds_batch).to(**self.tpdv)
        return_batch = check(return_batch).to(**self.tpdv)
        active_masks_batch = check(active_masks_batch).to(**self.tpdv)

        # Reshape to do in a single forward pass for all steps
        # 根据本次的采样，输入到动作网络和评价网络中，得到预测的价值、预测的动作以及对应的log概率，以及更新后的动作网络的RNN状态和更新后的值函数网络的RNN状态
        # 得到预测的价值、返回执行动作对应的log概率，以及动作分布的熵。这个函数主要用于在训练过程中评估智能体选择的动作的log概率和动作分布的熵，以便进行策略优化。
        values, action_log_probs, dist_entropy = self.policy.evaluate_actions(share_obs_batch,
                                                                              obs_batch,
                                                                              rnn_states_batch,
                                                                              rnn_states_critic_batch,
                                                                              actions_batch,
                                                                              masks_batch,
                                                                              available_actions_batch,
                                                                              active_masks_batch)
        # actor update ppo特有的ratio，因为是log所以可以用减法替代除法
        imp_weights = torch.exp(action_log_probs - old_action_log_probs_batch)

        surr1 = imp_weights * adv_targ # 这里的adv_targ是经过归一化处理的优势函数值，表示当前动作相对于平均水平的优势程度。这个值越大，说明当前动作越好；这个值越小，说明当前动作越差。
        surr2 = torch.clamp(imp_weights, 1.0 - self.clip_param, 1.0 + self.clip_param) * adv_targ

        # torch.min(surr1, surr2) = 取两者的最小值（这是 PPO 的精髓，保证策略更新是保守的、单调的）
        # 因为 PyTorch 优化器是做梯度下降（最小化 Loss），而 PPO 的目标是最大化期望回报，所以加负号把“最大化”变成“最小化”。
        if self._use_policy_active_masks: # 只计算“存活”智能体的平均 Loss，避免被“死亡”智能体的 Loss 拉低平均值，最主要这里是并行环境，所以在并行转换中有些智能体已经死亡了，这些智能体的 Loss 是没有意义的，所以需要排除掉这些智能体的 Loss。
            policy_action_loss = (-torch.sum(torch.min(surr1, surr2),
                                             dim=-1,
                                             keepdim=True) * active_masks_batch).sum() / active_masks_batch.sum()
        else:
            
            policy_action_loss = -torch.sum(torch.min(surr1, surr2), dim=-1, keepdim=True).mean()

        policy_loss = policy_action_loss

        self.policy.actor_optimizer.zero_grad()

        if update_actor: # 本次更新是否更新动作网络，如果不更新动作网络，那么就不计算动作网络的Loss，也不进行反向传播和优化器更新，这样就可以只更新值函数网络了。
            (policy_loss - dist_entropy * self.entropy_coef).backward()

        if self._use_max_grad_norm: # 是否使用最大梯度裁剪，如果使用了，那么就对动作网络的参数进行梯度裁剪，限制最大梯度范数为self.max_grad_norm，这样可以避免梯度爆炸的问题。
            actor_grad_norm = nn.utils.clip_grad_norm_(self.policy.actor.parameters(), self.max_grad_norm)
        else:
            actor_grad_norm = get_gard_norm(self.policy.actor.parameters()) # 这里仅计算，不做梯度裁剪
        # actor_grad_norm仅做监控

        self.policy.actor_optimizer.step()

        # critic update
        # values：新 Critic 对当前状态的预测
        # value_preds_batch: 旧 Critic 对当前状态的预测
        # return_batch:目标价值（Ground Truth）
        value_loss = self.cal_value_loss(values, value_preds_batch, return_batch, active_masks_batch)

        self.policy.critic_optimizer.zero_grad()

        (value_loss * self.value_loss_coef).backward()

        if self._use_max_grad_norm:
            critic_grad_norm = nn.utils.clip_grad_norm_(self.policy.critic.parameters(), self.max_grad_norm)
        else:
            critic_grad_norm = get_gard_norm(self.policy.critic.parameters())

        self.policy.critic_optimizer.step()

        # 这些值返回回去都是要监控的，记录到 Tensorboard 里面去的，方便后续分析训练过程中的情况的。
        return value_loss, critic_grad_norm, policy_loss, dist_entropy, actor_grad_norm, imp_weights

    def train(self, buffer, update_actor=True):
        """
        Perform a training update using minibatch GD.
        :param buffer: (SharedReplayBuffer) buffer containing training data. 共享充放缓冲区 todo SharedReplayBuffer有啥特点？
        :param update_actor: (bool) whether to update actor network. 是否更新动作网络，应该是为了控制训练的网络，更好的更新权重

        :return train_info: (dict) contains information regarding training update (e.g. loss, grad norms, etc).
        """
        # 如果使用了归一化，那么需要将模型预测的价值恢复到原始的分布
        # 然后才能计算优势函数
        if self._use_popart or self._use_valuenorm:
            advantages = buffer.returns[:-1] - self.value_normalizer.denormalize(buffer.value_preds[:-1])
        else:
            advantages = buffer.returns[:-1] - buffer.value_preds[:-1]
        # todo 移植的时候记得看下这边的shape
        # 这里是为了排除掉智能体已经死完的记录，避免将死完的记录拉入统计，拉低平均值
        advantages_copy = advantages.copy()
        advantages_copy[buffer.active_masks[:-1] == 0.0] = np.nan
        mean_advantages = np.nanmean(advantages_copy)
        std_advantages = np.nanstd(advantages_copy)
        advantages = (advantages - mean_advantages) / (std_advantages + 1e-5)

        # 训练的信息记录
        train_info = {}

        train_info['value_loss'] = 0
        train_info['policy_loss'] = 0
        train_info['dist_entropy'] = 0
        train_info['actor_grad_norm'] = 0
        train_info['critic_grad_norm'] = 0
        train_info['ratio'] = 0

        # 开启ppo的小轮次训练
        for _ in range(self.ppo_epoch):
            # todo 注释3个不同的网络形式
            if self._use_recurrent_policy:
                data_generator = buffer.recurrent_generator(advantages, self.num_mini_batch, self.data_chunk_length)
            elif self._use_naive_recurrent:
                data_generator = buffer.naive_recurrent_generator(advantages, self.num_mini_batch)
            else:
                data_generator = buffer.feed_forward_generator(advantages, self.num_mini_batch)
            
            # 遍历数据生成器
            for sample in data_generator:
                value_loss, critic_grad_norm, policy_loss, dist_entropy, actor_grad_norm, imp_weights \
                    = self.ppo_update(sample, update_actor)

                # 更新记录训练数据
                train_info['value_loss'] += value_loss.item()
                train_info['policy_loss'] += policy_loss.item()
                train_info['dist_entropy'] += dist_entropy.item()
                train_info['actor_grad_norm'] += actor_grad_norm
                train_info['critic_grad_norm'] += critic_grad_norm
                train_info['ratio'] += imp_weights.mean()

        # 记录训练的次数
        num_updates = self.ppo_epoch * self.num_mini_batch

        # 计算平均训练信息
        for k in train_info.keys():
            train_info[k] /= num_updates

        return train_info

    def prep_training(self):
        '''
        将动作、评价网络设置训练模式
        '''
        self.policy.actor.train()
        self.policy.critic.train()

    def prep_rollout(self):
        '''
        将动作、评价网络设置为eval状态
        '''
        self.policy.actor.eval()
        self.policy.critic.eval()

