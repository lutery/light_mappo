`ValueNorm` 是一个**价值函数的在线归一化模块**，核心作用是：**动态跟踪回报（returns）的均值和方差，并在训练时让 Critic 的输出始终处于一个稳定的数值范围**。

它的设计合理，运行机制涉及**指数移动平均（EMA）**和**偏置校正（Debiasing）**两个关键点。下面逐步拆解。

---

## 1. 为什么需要它？

在强化学习中，Critic 的优化目标是最小化一个 MSE 损失：

```
loss = (V(s) - R)²
```

这里 `R` 是折扣回报（discounted return）。随着训练的进行，`R` 的数值范围会剧烈变化——奖励的分布会漂移，导致 Critic 的输出需要不断"追赶"变化的目标值，训练变得不稳定。

**ValueNorm 的解决思路**：

> 对回报 `R` 做在线归一化（减去均值、除以标准差），让 Critic 始终在一个稳定的数值范围内学习，然后再把归一化后的输出转换回原始尺度。

---

## 2. 核心机理：指数移动平均（EMA）

### 跟踪两个统计量

ValueNorm 维护了三个 `nn.Parameter`（标记为 `requires_grad=False`，即不是可训练参数）：

| 参数 | 含义 |
|------|------|
| `running_mean` | 回报的均值 |
| `running_mean_sq` | 回报平方的均值 |
| `debiasing_term` | 偏置校正项 |

### 更新公式（`update` 方法）

```python
self.running_mean.mul_(weight).add_(batch_mean * (1.0 - weight))
self.running_mean_sq.mul_(weight).add_(batch_sq_mean * (1.0 - weight))
self.debiasing_term.mul_(weight).add_(1.0 * (1.0 - weight))
```

这本质上是一个**指数移动平均**：

\[
\mu_t = \beta \cdot \mu_{t-1} + (1-\beta) \cdot \text{batch\_mean}_t
\]

其中：
- `β` 默认 0.99999 → 更新非常缓慢，对历史数据"记忆"很长
- 第一个 batch 几乎决定初始值，后续 batch 微小拉偏

### `weight` 的两种模式

| 模式 | 触发条件 | `weight` 的计算 |
|------|---------|----------------|
| **per-element** | `per_element_update=True` | `weight = β^(batch_size)`，即 batch 越大，weight 越小，单次更新迈的步子越大 |
| **global**（默认） | `per_element_update=False` | `weight = β`，固定值 0.99999 |

per-element 模式的好处是：如果一次更新中看到了很多样本，会相应地更新更多，使得统计量的更新与样本量成正比。

---

## 3. 偏置校正（Debiasing）

这是从 **Adam 优化器**借鉴的思想。

### 问题

EMA 在初始阶段存在**零偏置**问题：

- `running_mean` 初始为 0
- 第一个 batch 来了之后，`running_mean` 变成 `0 * β + batch_mean * (1-β) = batch_mean * (1-β)`
- 这个值远小于真正的 `batch_mean`（因为 `1-β = 0.00001` 非常小）

如果直接使用 `running_mean`，前期的统计量会被严重低估。

### 解决：Debiasing Term

`debiasing_term` 也是一个 EMA：

```python
self.debiasing_term.mul_(weight).add_(1.0 * (1.0 - weight))
```

它的极限是趋近于 1。初始阶段小于 1，用它对 `running_mean` 做除法：

```python
debiased_mean = self.running_mean / self.debiasing_term.clamp(min=self.epsilon)
```

**效果**：
- 第 1 步：`running_mean = batch_mean * 0.00001`，`debiasing_term = 0.00001`，`debiased_mean = batch_mean`（正确）
- 第 2 步：`debiasing_term ≈ 0.00002`，`running_mean` 小幅更新，比值仍接近真实均值
- 随着步数增多，`debiasing_term → 1`，`running_mean` 直接等于真实均值

### 为什么要加 `clamp(min=1e-2)`？

防止极早期 `debiasing_term` 为 0 时出现除零错误。

---

## 4. 归一化与反归一化

### `normalize`（第 59-68 行）

```python
def normalize(self, input_vector):
    mean, var = self.running_mean_var()
    out = (input_vector - mean) / sqrt(var)
    return out
```

作用：
- 将回报 `R` 归一化为均值为 0、方差为 1 的标准分布
- Critic 训练的 target 变成 `(R - μ) / σ`，数值稳定

### `denormalize`（第 70-81 行）

```python
def denormalize(self, input_vector):
    mean, var = self.running_mean_var()
    out = input_vector * sqrt(var) + mean
    return out
```

作用：
- 将 Critic 的输出（在归一化空间中）还原回原始尺度
- 用于计算 GAE 时与原始奖励匹配（`r + γV(s')` 中的 `V` 必须是原始尺度）

---

## 5. 在 MAPPO 中的使用链路

看 `algorithms/algorithm/r_mappo.py` 中的用法：

```python
if self._use_popart:
    self.value_normalizer = self.policy.critic.v_out  # PopArt 自带归一化
elif self._use_valuenorm:
    self.value_normalizer = ValueNorm(1, device=self.device)  # ValueNorm
else:
    self.value_normalizer = None  # 不归一化
```

### 训练时的调用链

```
buffer.compute_returns(next_value, self.trainer.value_normalizer)
    │
    ▼  (shared_buffer.py)
   在 GAE 计算中：
   value_normalizer.denormalize(self.value_preds[step+1])
   → 把 Critic 的归一化输出拉回原始尺度，用于计算 TD error: δ = r + γV' - V
   
   在 return 计算后：
   value_normalizer.update(returns)
   → 在线更新回报的均值和方差
```

```
r_mappo.py cal_value_loss:
    value_normalizer.normalize(return_batch)
    → 把回报归一化，与 Critic 的归一化输出计算 MSE
```

### 流程示意图

```
原始回报 R ──→ normalize() ──→ (R-μ)/σ ──→ 与归一化V计算MSELoss
                                            ↓
                                         Critic更新
                                            ↓
                           denormalize() ──→ V原始值 ──→ GAE计算
                                            ↓
                           update() ──→ 更新μ和σ
```

---

## 6. 与 PopArt 的区别

项目中有两个归一化选项，互斥：

| | **ValueNorm** | **PopArt** |
|---|---|---|
| 方法 | 独立的 EMA 统计器 | 将归一化层直接嵌入 Critic 输出层 |
| 归一化方式 | 在线统计 + 数据预处理 | 通过可学习的参数做归一化 |
| 梯度影响 | 不影响 Critic 梯度 | 归一化参数会参与梯度传播 |
| 复杂度 | 简单、轻量 | 更复杂 |
| 本项目默认 | 通过 `--use_valuenorm` 启用 | 通过 `--use_popart` 启用 |

---

## 7. 一句话总结

`ValueNorm` 相当于一个**滑动的自适应归一化层**：它实时跟踪回报的分布变化，把 Critic 的优化目标保持在稳定的数值范围内，避免了回报分布漂移导致的不稳定性。在 MAPPO 中，这是稳定大规模训练的重要工程技巧。