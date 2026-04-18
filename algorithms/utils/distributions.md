`torch.distributions.Normal` 的 `log_prob` 是**给定某个具体数值 x 时，这个正态分布的概率密度函数（PDF）的对数值**。

---

## 1. 数学公式直观解释

正态分布的 PDF 公式：

\[
f(x|\mu,\sigma) = \frac{1}{\sigma\sqrt{2\pi}} \exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)
\]

取自然对数（`log_prob`）后：

\[
\log f(x|\mu,\sigma) = -\frac{1}{2}\left[\log(2\pi) + 2\log\sigma + \frac{(x-\mu)^2}{\sigma^2}\right]
\]

这个值可以正可以负，因为 PDF 本身 ≤ 1，所以对数通常 ≤ 0。

---

## 2. 在 PyTorch 中的基本用法

```python
import torch.distributions as dist

# 创建一个正态分布：均值 0，标准差 1
normal = dist.Normal(loc=0.0, scale=1.0)

# 计算 x=0.5 处的对数概率密度
log_prob = normal.log_prob(torch.tensor(0.5))
# 约等于 -0.9189（因为标准正态在 0 处 log_prob=-0.9189）
```

---

## 3. 在 MAPPO 项目中的实际应用

你看的 `distributions.py` 里，第 32-40 行定义了 `FixedNormal` 类：

```python
class FixedNormal(torch.distributions.Normal):
    def log_probs(self, actions):
        return super().log_prob(actions).sum(-1, keepdim=True)
```

这里做了两个重要处理：

### (1) `log_probs`（注意复数 s）与 `log_prob` 的区别

- `log_prob`：PyTorch 原生的方法，对**每个样本点**计算对数概率
- `log_probs`：本项目自定义的方法，做了 `.sum(-1, keepdim=True)`

### (2) 为什么要 `.sum(-1)`？

假设你的动作空间是 2 维（比如机器人 x 方向力和 y 方向力），策略网络输出：
- `mean = [μ₁, μ₂]`
- `std = [σ₁, σ₂]`

那么 `FixedNormal(mean, std)` 实际上定义了一个**二维独立高斯分布**（对角协方差矩阵）。当我们采样一个动作：

```python
action = dist.sample()  # shape: [batch_size, 2]，比如 [[0.3, -0.1]]
```

计算这个动作的对数概率时：
```python
# log_prob 会对每个维度单独计算
log_prob_per_dim = super().log_prob(actions)  # shape: [batch_size, 2]
# 例如：[[-1.2, -0.8]]

# 因为各维度独立，联合概率 = 各维度概率的乘积
# 对数域中就是求和
log_prob_total = log_prob_per_dim.sum(-1, keepdim=True)  # shape: [batch_size, 1]
# 例如：[[-2.0]]
```

---

## 4. 在 PPO/MAPPO 训练中的作用

以 `r_actor_critic.py` 中的 `evaluate_actions` 为例：

```python
action_log_probs, dist_entropy = self.act.evaluate_actions(actor_features, action, ...)
```

这里 `action_log_probs` 就是当前策略对**历史上执行过的动作**的 `log_probs`。它在 PPO 的 clipped surrogate objective 中用于计算重要性采样比率：

\[
r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_\text{old}}(a_t|s_t)} = \exp\left(\log\pi_\theta(a_t|s_t) - \log\pi_{\theta_\text{old}}(a_t|s_t)\right)
\]

PPO 的损失函数里：
\[
L^{CLIP}(\theta) = \mathbb{E}_t\left[\min\left(r_t(\theta)\hat{A}_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\right)\right]
\]

所以 `log_probs` 是 PPO 算法**最核心的数值**之一。

---

## 5. 可视化理解

想象一个一维高斯分布（μ=0, σ=1）：
- 在 x=0 处，PDF 最高（≈0.3989），log_prob ≈ -0.9189
- 在 x=±1 处，PDF 降低（≈0.2420），log_prob ≈ -1.4189
- 在 x=±2 处，PDF 更低（≈0.0540），log_prob ≈ -2.9189

**对数概率的绝对值越大，说明该动作越"不常见"（越偏离均值）。** 这直接影响到 PPO 的更新幅度：偏离当前策略均值越远的动作，如果带来高优势值，策略更新会更激进；但如果优势值为负，则会被严重抑制。

---

## 6. 总结要点

1. **`log_prob`**：单个样本点在高斯分布下的对数概率密度
2. **`log_probs`（本项目）**：多维动作各维度对数概率之和（因为维度独立）
3. **在 PPO 中的作用**：计算重要性采样比率，决定策略更新的方向和幅度
4. **数值特性**：通常为负值，绝对值越大表示动作越"意外"
5. **梯度**：`log_prob` 是可导的，梯度会反向传播更新策略网络的 μ 和 σ

所以，当你看到代码中 `action_log_probs` 时，它本质上是在回答："**在当前策略下，做出这个动作的'惊讶程度'是多少？**"