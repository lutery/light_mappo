import torch
import torch.nn as nn

"""RNN modules."""


class RNNLayer(nn.Module):
    def __init__(self, inputs_dim, outputs_dim, recurrent_N, use_orthogonal):
        '''
        RNN循环神经网络层，输入是一个特征向量，输出也是一个特征向量，但考虑了时间维度的信息。RNN层的参数包括输入和输出的维度、循环层数、是否使用正交初始化等。
        :param inputs_dim: (int) dimension of the input feature vector.
        :param outputs_dim: (int) dimension of the output feature vector.
        :param recurrent_N: (int) number of recurrent layers. 多少层循环神经网络。
        :param use_orthogonal: (bool) whether to use orthogonal initialization. 是否使用正交初始化。
        '''
        super(RNNLayer, self).__init__()
        self._recurrent_N = recurrent_N # 循环层数
        self._use_orthogonal = use_orthogonal

        # todo 这里的循环是输入啥？啥时候状体啊重制？
        self.rnn = nn.GRU(inputs_dim, outputs_dim, num_layers=self._recurrent_N)
        for name, param in self.rnn.named_parameters():
            if 'bias' in name:
                nn.init.constant_(param, 0)
            elif 'weight' in name:
                if self._use_orthogonal:
                    nn.init.orthogonal_(param)
                else:
                    nn.init.xavier_uniform_(param)
        self.norm = nn.LayerNorm(outputs_dim)

    def forward(self, x, hxs, masks):
        '''
        x: 输入特征向量，形状为（batch_size, feature_dim），这是一个环境单帧的特征向量。
        hxs: RNN的隐藏状态，形状为（batch_size， num_layers, hidden_dim），这是RNN的内部状态，用于捕捉时间维度的信息。
        masks: 用于标记哪些状态需要重置RNN的隐藏状态，形状为（batch_size, 1），当mask为0时，表示对应的状态需要重置RNN的隐藏状态。 todo 这个mask是啥？应该是用来标记哪些状态需要重置RNN的隐藏状态的吧？ 其实应该是由于是batch，所有有些环境结束了，需要把对应的隐藏状态重置为0，这个mask就是用来标记哪些环境结束了，需要重置隐藏状态的。
        '''
        if x.size(0) == hxs.size(0): # RNN由不同的输出shape，所以需要判断下，这个输出的隐藏层shape和输入的特征向量的shape是否匹配，如果匹配则直接输入RNN，否则需要先把输入的特征向量reshape成（T, N, -1）的形状，其中T是时间维度，N是batch_size，然后再输入RNN。
            x, hxs = self.rnn(x.unsqueeze(0),
                              (hxs * masks.repeat(1, self._recurrent_N).unsqueeze(-1)).transpose(0, 1).contiguous())
            x = x.squeeze(0)
            hxs = hxs.transpose(0, 1)
        else:
            # x is a (T, N, -1) tensor that has been flatten to (T * N, -1)
            N = hxs.size(0)
            T = int(x.size(0) / N)

            # unflatten
            x = x.view(T, N, x.size(1)) # 将输入的特征向量从（T * N, feature_dim）reshape成（T, N, feature_dim）的形状，其中T是时间维度，N是batch_size，feature_dim是特征向量的维度。

            # Same deal with masks
            masks = masks.view(T, N)

            # Let's figure out which steps in the sequence have a zero for any agent
            # We will always assume t=0 has a zero in it as that makes the logic cleaner
            # 具体看md文档
            has_zeros = ((masks[1:] == 0.0)
                         .any(dim=-1)
                         .nonzero()
                         .squeeze()
                         .cpu())

            # +1 to correct the masks[1:]
            if has_zeros.dim() == 0: # 这个判断是为了处理只有一个环境的情况，因为如果只有一个环境，那么has_zeros就是一个标量，而不是一个向量，所以需要把它转换成一个长度为1的列表，这样后续的代码就可以统一处理了。
                # Deal with scalar
                has_zeros = [has_zeros.item() + 1]
            else:
                has_zeros = (has_zeros + 1).numpy().tolist()

            # add t=0 and t=T to the list 
            # 这里是找到了所有的时间步中，哪些时间步的mask为0，也就是哪些时间步的环境结束了，然后把这些时间步的索引记录下来，最后再把t=0和t=T也加入到这个列表中，这样就可以把整个序列分成若干段，每段之间的时间步都是连续的，并且每段的开始和结束都是环境结束的时间步。
            has_zeros = [0] + has_zeros + [T]

            hxs = hxs.transpose(0, 1)

            outputs = []
            # todo 后续移植调试的时候好好看这里的变化
            for i in range(len(has_zeros) - 1): # 按照找到的存在某个batch需要重置状态的时间步，把输入的特征向量分成若干段，每段之间的时间步都是连续的，并且每段的开始和结束都是环境结束的时间步，然后把每段的特征向量输入RNN进行处理，最后再把处理后的结果拼接起来。这样就可以保证在处理每段特征向量时，RNN的隐藏状态是正确的，因为在每段的开始时，RNN的隐藏状态已经被重置了。
                # We can now process steps that don't have any zeros in masks together!
                # This is much faster
                start_idx = has_zeros[i]
                end_idx = has_zeros[i + 1]
                temp = (hxs * masks[start_idx].view(1, -1, 1).repeat(self._recurrent_N, 1, 1)).contiguous()
                rnn_scores, hxs = self.rnn(x[start_idx:end_idx], temp)
                outputs.append(rnn_scores)

            # assert len(outputs) == T
            # x is a (T, N, -1) tensor
            # 将所有段的处理结果拼接起来，得到一个形状为（T, N, feature_dim）的张量，然后再把它reshape成（T * N, feature_dim）的形状，这样就可以和输入的特征向量的形状匹配了。
            # todo 但是这里由于是一个单帧的环境，所以应该是T=1的，
            x = torch.cat(outputs, dim=0)

            # flatten
            x = x.reshape(T * N, -1)
            hxs = hxs.transpose(0, 1)

        x = self.norm(x)
        return x, hxs
