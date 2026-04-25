这是一个很好的问题，正好触及 MARL（多智能体强化学习）的核心设计。让我从直觉到原理、从整体到代码实现，系统地讲清楚。

---

## 1. 直觉层面：一个类比

| | **PPO（单智能体）** | **MAPPO（多智能体）** |
|---|---|---|
| **场景** | 一个人自己下棋，自己跟自己复盘 | 五个人组队打王者荣耀，需要配合 |
| **Critic** | 只看自己面前的棋盘就能判断局势 | 要看所有队友的位置、血量、技能 CD 才能准判断局势 |
| **Actor** | 自己一个人决策 | 所有队友可以用同一套打法（参数共享），也可以各自为战（独立策略） |
| **核心挑战** | 环境是平稳的，自己策略变了环境不变 | 环境是**非平稳的**——队友策略也在变，你看到的"环境"一直在漂移 |

---

## 2. 最本质的区别：三个"非"

MAPPO 主要解决单智能体 PPO 在多智能体场景下遇到的三个问题：

| 问题 | 普通 PPO 的做法 | MAPPO 的解法 |
|------|----------------|-------------|
| **非平稳性** | 假设环境转移概率稳定 | 引入**中心化 Critic**，每个智能体的 Critic 看到所有智能体的观测，从而理解队友策略变化带来的影响 |
| **部分可观性** | 智能体只看自己的观测 | Critic 能看到全局，Actor 执行时仍然只用局部观测（**CTDE 框架**） |
| **信用分配** | 单个奖励直接归因到自身 | 中心化 Critic 可以结合全局信息更准确地判断每个智能体对团队奖励的贡献 |

---

## 3. 架构对比：CTDE（Centralized Training with Decentralized Execution）

这是 MAPPO 最核心的设计模式。

```
普通 PPO:
                     ┌──────┐
   obs ────────────▶│Actor │──▶ action
                     └──────┘
   obs ────────────▶│Critic│──▶ value

MAPPO:
  执行时（Decentralized Execution）:
   agent_1: obs_1 ──▶Actor──▶ action_1
   agent_2: obs_2 ──▶Actor──▶ action_2

  训练时（Centralized Training）:
   agent_1: [obs_1, obs_2] ──▶Critic──▶ value_1  (全局观测!)
   agent_2: [obs_1, obs_2] ──▶Critic──▶ value_2  (全局观测!)
```

### 对应项目代码

**Actor 与 Critic 的输入维度不同**（`r_actor_critic.py`）：

```python
# Actor：只用局部观测
class R_Actor(nn.Module):
    def __init__(self, args, obs_space, action_space, device):
        obs_shape = get_shape_from_obs_space(obs_space)  # 单个智能体的 obs_dim
        self.base = base(args, obs_shape)

# Critic：使用中心化观测空间
class R_Critic(nn.Module):
    def __init__(self, args, cent_obs_space, device):
        cent_obs_shape = get_shape_from_obs_space(cent_obs_space)  # 所有智能体拼起来的 obs_dim × N
        self.base = base(args, cent_obs_shape)
```

**训练时 Critic 拿到全局观测**（`runner/shared/env_runner.py` 第 116-122 行）：

```python
if self.use_centralized_V:
    share_obs = obs.reshape(self.n_rollout_threads, -1)  # 所有智能体的观测拼起来
    share_obs = np.expand_dims(share_obs, 1).repeat(self.num_agents, axis=1)
    # 每个智能体的 Critic 都拿到 [obs₁, obs₂, ...]
```

---

## 4. 两个关键的"开关"参数

本项目通过两个配置参数，在 PPO 和 MAPPO 之间切换：

| 参数 | True | False | 对应算法 |
|------|------|-------|---------|
| `share_policy` | 所有智能体**共享同一套** Actor 和 Critic | 每个智能体**各自独立**一套网络 | 对应参数共享 vs 独立学习 |
| `use_centralized_V` | Critic 输入是所有智能体的**拼接观测** | Critic 输入是**单智能体自己的观测** | 这是 MAPPO vs IPPO 的分水岭 |

### 四种组合

| `share_policy` | `use_centralized_V` | 等价算法 |
|:---:|:---:|---------|
| ✅ | ✅ | **MAPPO（完整版）**——参数共享 + 中心化 Critic |
| ✅ | ❌ | 参数共享 + 去中心化 Critic（较少见） |
| ❌ | ✅ | **MAA2C-like**——独立策略但中心化价值函数 |
| ❌ | ❌ | **IPPO**——每个智能体独立 PPO，完全不共享信息 |

---

## 5. 数据流差异：batch 的组织方式

### 普通 PPO 的数据组织

```
观测: [batch, obs_dim]
动作: [batch, action_dim]
奖励: [batch, 1]
```

### MAPPO 的数据组织

```
观测: [episode_length, n_rollout_threads, num_agents, obs_dim]
                                       ↑
                                 多了智能体维度
```

例如在 `shared_buffer.py` 中：
```python
self.share_obs = np.zeros(
    (self.episode_length + 1, self.n_rollout_threads, num_agents, *share_obs_shape),
    dtype=np.float32)
```

每个时间步的每个环境、每个智能体都有自己的数据。

### forward 时如何处理多智能体维度

**Shared 模式**（`runner/shared/env_runner.py` 第 137-143 行）：
```python
# 把所有智能体拼成一个 batch，一次 forward 得到所有输出
value = self.trainer.policy.get_actions(
    np.concatenate(self.buffer.share_obs[step]),  # [N*M, obs_dim]
    ...
)
# 然后 split 回各个智能体
values = np.array(np.split(_t2n(value), self.n_rollout_threads))  # [N, M, 1]
```

**Separated 模式**（`runner/separated/env_runner.py`）：
```python
# 每个智能体单独 forward
for agent_id in range(self.num_agents):
    value, action, ... = self.trainer[agent_id].policy.get_actions(...)
```

---

## 6. 训练的差异：优势计算中的 mask 处理

普通 PPO 只需要一个 `mask`（标记 episode 是否结束）。

MAPPO 需要**三个**：

| 标记 | 作用 | 示例 |
|------|------|------|
| `masks` | episode 是否结束 | `0` = 整轮结束 |
| `bad_masks` | 是否是真实终止而非截断 | `0` = 被截断 |
| `active_masks` | 单个智能体是否还活跃 | `0` = 该智能体已死亡 |

最后一个 `active_masks` 是 MAPPO 特有的。因为多智能体场景中，某些智能体可能提前死亡（`active_mask=0`），但其他智能体和整个 episode 还在继续（`mask=1`）。

---

## 7. MAPPO v.s. IPPO 的核心区别

| | **MAPPO** | **IPPO** |
|---|---|---|
| Critic 输入 | **全局观测**（所有智能体拼起来） | **局部观测**（只看自己） |
| 非平稳性处理 | Critic 能观测到队友的策略变化 | 无法区分环境变化是队友策略变化导致的 |
| 信用分配 | 全局信息有助于理解团队贡献 | 难以区分团队奖励中自己的贡献 |
| 适用场景 | **紧密合作**任务（需协调） | **竞争/松散合作**任务 |
| 计算量 | 更大（Critic 输入维度 = N×obs_dim） | 小（与智能体数无关） |

---

## 8. 总结一句话

> **MAPPO 和普通 PPO 的核心区别不是算法本身的更新公式不同（两者都使用 clipped surrogate objective），而是数据组织架构不同**——MAPPO 引入了一个**智能体维度**，并通过 CTDE 框架让 Critic 看到全局信息，从而解决多智能体环境中的**非平稳性**和**信用分配**问题。

PPO 的更新公式在两种算法中完全一样：
```python
# r_mappo.py 第 135-138 行——和单智能体 PPO 完全相同
imp_weights = torch.exp(action_log_probs - old_action_log_probs_batch)
surr1 = imp_weights * adv_targ
surr2 = torch.clamp(imp_weights, 1.0 - self.clip_param, 1.0 + self.clip_param) * adv_targ
policy_action_loss = -torch.sum(torch.min(surr1, surr2), ...)
```

不同之处全在于**多智能体的数据组织和架构设计**——这才是 MAPPO 的精髓所在。