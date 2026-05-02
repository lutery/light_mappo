from .distributions import Bernoulli, Categorical, DiagGaussian
import torch
import torch.nn as nn

class ACTLayer(nn.Module):
    """
    MLP Module to compute actions.
    :param action_space: (gym.Space) action space. 根据动作空间的类型选择使用不同的输出层。
    :param inputs_dim: (int) dimension of network input. 输入是特征向量的维度。
    :param use_orthogonal: (bool) whether to use orthogonal initialization. 是否使用正交初始化。
    :param gain: (float) gain of the output layer of the network. 输出层的增益。
    """
    def __init__(self, action_space, inputs_dim, use_orthogonal, gain):
        super(ACTLayer, self).__init__()
        self.mixed_action = False
        self.multi_discrete = False
        self.continuous_action = False

        if action_space.__class__.__name__ == "Discrete":
            action_dim = action_space.n
            self.action_out = Categorical(inputs_dim, action_dim, use_orthogonal, gain)
        elif action_space.__class__.__name__ == "Box":
            self.continuous_action = True
            action_dim = action_space.shape[0]
            self.action_out = DiagGaussian(inputs_dim, action_dim, use_orthogonal, gain)
        elif action_space.__class__.__name__ == "MultiBinary":
            action_dim = action_space.shape[0]
            self.action_out = Bernoulli(inputs_dim, action_dim, use_orthogonal, gain)
        elif action_space.__class__.__name__ == "MultiDiscrete":
            self.multi_discrete = True
            action_dims = action_space.high - action_space.low + 1
            self.action_outs = []
            for action_dim in action_dims:
                self.action_outs.append(Categorical(inputs_dim, action_dim, use_orthogonal, gain))
            self.action_outs = nn.ModuleList(self.action_outs)
        else:  # discrete + continous
            self.mixed_action = True
            continous_dim = action_space[0].shape[0]
            discrete_dim = action_space[1].n
            self.action_outs = nn.ModuleList([DiagGaussian(inputs_dim, continous_dim, use_orthogonal, gain), Categorical(
                inputs_dim, discrete_dim, use_orthogonal, gain)])
    
    def forward(self, x, available_actions=None, deterministic=False):
        """
        Compute actions and action logprobs from given input.
        :param x: (torch.Tensor) input to network. 输入是特征向量。 shape是（batch_size, feature_dim）
        :param available_actions: (torch.Tensor) denotes which actions are available to agent todo 看起来是限制动作空间的，todo
                                  (if None, all actions available)
        :param deterministic: (bool) whether to sample from action distribution or return the mode. 是否使用确定性动作（取最大概率的动作）还是采样动作

        :return actions: (torch.Tensor) actions to take.
        :return action_log_probs: (torch.Tensor) log probabilities of taken actions.
        """
        if self.mixed_action: # 针对混合动作空间
            actions = []
            action_log_probs = []
            for action_out in self.action_outs: # 根据上面的定义，分别预测连续动作和离散动作的分布，然后根据是否使用确定性动作来选择动作，最后计算选择的动作的log概率，并把它们拼接起来返回。
                action_logit = action_out(x)
                action = action_logit.mode() if deterministic else action_logit.sample()
                action_log_prob = action_logit.log_probs(action)
                actions.append(action.float())
                action_log_probs.append(action_log_prob)

            actions = torch.cat(actions, -1) # 将连续动作和离散动作拼接起来，得到一个形状为（batch_size, action_dim）的张量，其中action_dim是连续动作和离散动作的维度之和。
            action_log_probs = torch.sum(torch.cat(action_log_probs, -1), -1, keepdim=True)

        elif self.multi_discrete: # 针对多离散动作空间
            actions = []
            action_log_probs = []
            for action_out in self.action_outs:
                action_logit = action_out(x)
                action = action_logit.mode() if deterministic else action_logit.sample() 
                action_log_prob = action_logit.log_probs(action)
                actions.append(action)
                action_log_probs.append(action_log_prob)

            actions = torch.cat(actions, -1) # 将多个离散动作拼接起来，得到一个形状为（batch_size, action_dim）的张量，其中action_dim是所有离散动作的维度之和。
            action_log_probs = torch.cat(action_log_probs, -1)
        elif self.continuous_action:
            # actions = []
            # action_log_probs = []
            action_logit = self.action_out(x)
            # 对于连续动作来说，确定性动作就是取均值，而不是采样，所以直接返回均值即可。对于离散动作来说，确定性动作就是取最大概率的动作，所以需要调用mode()方法来获取最大概率的动作。最后计算选择的动作的log概率，并把它们拼接起来返回。
            actions = action_logit.mode() if deterministic else action_logit.sample()
            action_log_probs = action_logit.log_probs(actions) # 计算得到的动作的log概率，shape是（batch_size, 1）。对于连续动作来说，action_logit.log_probs(actions)返回的是一个形状为（batch_size, action_dim）的张量，其中action_dim是连续动作的维度，所以需要把它们沿着最后一个维度求和，得到一个形状为（batch_size, 1）的张量，这样就可以和离散动作的log概率的形状匹配了。对于离散动作来说，action_logit.log_probs(actions)返回的就是一个形状为（batch_size, 1）的张量，所以不需要再进行求和了。
            # actions.append(action.float())
            # action_log_probs.append(action_log_prob)
            # actions = torch.cat(actions, -1)
            # action_log_probs = torch.sum(torch.cat(action_log_probs, -1), -1, keepdim=True)
        else:
            action_logits = self.action_out(x, available_actions)
            actions = action_logits.mode() if deterministic else action_logits.sample() 
            action_log_probs = action_logits.log_probs(actions)
        
        # 返回预测的动作以及对应的log概率，动作的形状是（batch_size, action_dim），log概率的形状是（batch_size, 1）。对于离散动作来说，action_dim就是离散动作的维度；对于连续动作来说，action_dim就是连续动作的维度；对于混合动作来说，action_dim就是连续动作和离散动作的维度之和。
        return actions, action_log_probs

    def get_probs(self, x, available_actions=None):
        """
        Compute action probabilities from inputs.
        :param x: (torch.Tensor) input to network.
        :param available_actions: (torch.Tensor) denotes which actions are available to agent
                                  (if None, all actions available)

        :return action_probs: (torch.Tensor)
        """
        if self.mixed_action or self.multi_discrete:
            action_probs = []
            for action_out in self.action_outs:
                action_logit = action_out(x)
                action_prob = action_logit.probs
                action_probs.append(action_prob)
            action_probs = torch.cat(action_probs, -1)
        else:
            action_logits = self.action_out(x, available_actions)
            action_probs = action_logits.probs
        
        return action_probs

    def evaluate_actions(self, x, action, available_actions=None, active_masks=None):
        """
        Compute log probability and entropy of given actions.
        计算指定动作的log概率值，以及动作分布的熵。这个函数主要用于在训练过程中评估智能体选择的动作的log概率和动作分布的熵，以便进行策略优化。
        :param x: (torch.Tensor) input to network. 经过特征提取后的观察
        :param action: (torch.Tensor) actions whose entropy and log probability to evaluate. 与真实环境交互选择的动作
        :param available_actions: (torch.Tensor) denotes which actions are available to agent 
                                                              (if None, all actions available) 每个智能体能用的动作
        :param active_masks: (torch.Tensor) denotes whether an agent is active or dead. 表示第step步时智能体是否还活着

        :return action_log_probs: (torch.Tensor) log probabilities of the input actions. 
        :return dist_entropy: (torch.Tensor) action distribution entropy for the given inputs.
        """
        if self.mixed_action: # 混合离散、连续动作
            a, b = action.split((2, 1), -1) # -1 表示在最后一个维度上分割，2表示最后一个维度取前2个元素作为连续动作的值，1表示最后一个维度取后1个作为离散动作的值
            b = b.long() 
            action = [a, b] # 这里不是绝对的，根据你实际的情况进行组合连续动作和离散动作的方式进行调整
            action_log_probs = [] # 计算每个动作的log概率
            dist_entropy = [] # 计算动作的熵
            # 对于混合动作，需要分别预测连续和离散动作，这里的self.action_outs就是在轮流预测动作
            for action_out, act in zip(self.action_outs, action):
                action_logit = action_out(x) # 这里预测的action_logit是一个分布对象，包含了预测的动作分布的参数，比如均值和方差（对于连续动作）或者每个动作的概率（对于离散动作）。然后根据是否使用确定性动作来选择动作，最后计算选择的动作的log概率，并把它们拼接起来返回。
                action_log_probs.append(action_logit.log_probs(act)) # 根据实际执行的动作计算log概率，shape是（batch_size, 1）。对于连续动作来说，action_logit.log_probs(act)返回的是一个形状为（batch_size, action_dim）的张量，其中action_dim是连续动作的维度，所以需要把它们沿着最后一个维度求和，得到一个形状为（batch_size, 1）的张量，这样就可以和离散动作的log概率的形状匹配了。对于离散动作来说，action_logit.log_probs(act)返回的就是一个形状为（batch_size, 1）的张量，所以不需要再进行求和了。
                if active_masks is not None:
                    # 这里的判断只是用来判断维度是否相同
                    # 最终的计算公式是一致的
                    # active_masks 表示当前状态下哪些智能体还活着，哪些已经死亡了
                    # 死亡的智能体不应该对熵继续产生影响，因为其已经不会继续探索了
                    # 所以需要将其进行屏蔽
                    # 计算公式是：先计算每个智能体的动作分布的熵，然后乘以active_masks进行屏蔽，最后求和并除以active_masks的总和，得到平均熵。这样就可以保证只有活着的智能体对熵产生影响了。
                    if len(action_logit.entropy().shape) == len(active_masks.shape):
                        dist_entropy.append((action_logit.entropy() * active_masks).sum()/active_masks.sum()) 
                    else:
                        dist_entropy.append((action_logit.entropy() * active_masks.squeeze(-1)).sum()/active_masks.sum())
                else:
                    dist_entropy.append(action_logit.entropy().mean())
            
            # 将连续动作和离散动作的log概率拼接起来
            # torch.cat(action_log_probs, -1) shape 是（batch_size, 2）
            # torch.sum(torch.cat(action_log_probs, -1), -1, keepdim=True) shape 是（batch_size, 1），表示连续动作和离散动作的log概率之和。
            # 对于混合动作来说，最终的log概率是连续动作和离散动作的log概率之和，因为它们是独立的，所以可以直接相加
            action_log_probs = torch.sum(torch.cat(action_log_probs, -1), -1, keepdim=True)
            # 这里是将离散动作和连续动作的熵进行加权平均，至于为什么要分权重是因为连续动作和离散动作的熵的量级可能不一样，所以需要进行调整，具体的权重可以根据实际情况进行调整
            # ，这里只是一个示例，可能并不适用于所有的情况。
            dist_entropy = dist_entropy[0] / 2.0 + dist_entropy[1] / 0.98 #! dosen't make sense

        elif self.multi_discrete: # 多离散动作
            # 这里的0，1是交换张量的前两个维度
            # 一般来说这里的action 输入的shape is action 的原始形状是 [N, K]：
            # N：样本数量（batch size）
            # K：子动作空间的数量（例如 2 个：移动、攻击）
            # 交换后 action 的形状是 [K, N]，即每个子动作空间对应一个 [N] 的张量，表示每个样本在该子动作空间中的动作选择。
            # 这么做是为了方便后续的in zip(self.action_outs, action)
            # 这里可以直接单独遍历每个动作空间的动作
            action = torch.transpose(action, 0, 1) 
            action_log_probs = []
            dist_entropy = []
            for action_out, act in zip(self.action_outs, action): # 对于多离散动作来说，其单独预测每一个离散动作，所以这里要按照独立的离散动作的维度进行遍历
                action_logit = action_out(x) # 预测动作分布
                action_log_probs.append(action_logit.log_probs(act)) # 根据实际执行的动作计算这个动作的log概率，shape是（batch_size, 1）。
                # 计算动作的熵，action_logit.entropy()是torch自带分布方法中的一个方法
                if active_masks is not None:
                    dist_entropy.append((action_logit.entropy()*active_masks.squeeze(-1)).sum()/active_masks.sum())
                else:
                    dist_entropy.append(action_logit.entropy().mean())

            # 将分离的多个离散动作的log概率拼接起来，得到一个形状为（batch_size, K）的张量，
            # 其中K是子动作空间的数量。对于多离散动作来说，
            # 最终的log概率是每个子动作空间的log概率的拼接
            action_log_probs = torch.cat(action_log_probs, -1) # ! could be wrong
            dist_entropy = torch.tensor(dist_entropy).mean() # 将做个熵直接平均，估计是因为量级差不多，所以不用加权

        elif self.continuous_action:
            # a, b = action.split((2, 1), -1)
            # b = b.long()
            # action = [a, b]
            action_log_probs = []
            dist_entropy = []
            # for action_out, act in zip(self.action_outs, action):
            action_logit = self.action_out(x) # 得到一个连续动作的分布对象
            action_log_probs.append(action_logit.log_probs(action)) 
            # 同上
            if active_masks is not None:
                if len(action_logit.entropy().shape) == len(active_masks.shape):
                    dist_entropy.append((action_logit.entropy() * active_masks).sum() / active_masks.sum())
                else:
                    dist_entropy.append(
                        (action_logit.entropy() * active_masks.squeeze(-1)).sum() / active_masks.sum())
            else:
                dist_entropy.append(action_logit.entropy().mean())

            # 由于连续动作可能有多个维度，这里将每个维度的log概率进行求和，得到一个形状为（batch_size, 1）的张量，这样就可以和离散动作的log概率的形状匹配了。
            # 对于连续动作来说，最终的log概率是每个维度的log概率之和，因为它们是独立的，所以可以直接相加
            action_log_probs = torch.sum(torch.cat(action_log_probs, -1), -1, keepdim=True)
            dist_entropy = dist_entropy[0] # / 2.0 + dist_entropy[1] / 0.98  # ! dosen't make sense

        else:
            # 纯粹的离散动作
            # 具体过程同上
            action_logits = self.action_out(x, available_actions)
            action_log_probs = action_logits.log_probs(action)
            if active_masks is not None:
                dist_entropy = (action_logits.entropy()*active_masks.squeeze(-1)).sum()/active_masks.sum()
            else:
                dist_entropy = action_logits.entropy().mean()
        
        return action_log_probs, dist_entropy
