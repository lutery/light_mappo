这两个目录对应 MAPPO 的两种训练模式，核心区别是：**所有智能体是共享同一套策略网络，还是各自拥有独立的策略网络**。

### 一句话概括

| 目录 | 模式 | 含义 |
|------|------|------|
| `runner/shared/` | **参数共享** | 所有智能体共用 **1 个** Actor + **1 个** Critic |
| `runner/separated/` | **独立策略** | 每个智能体各自有 **独立的** Actor + Critic |

---

### 代码层面的具体区别

#### 1. 网络创建（base_runner.py）

**shared**：只创建 **1 个** Policy 和 **1 个** Trainer
```python
self.policy = Policy(...)          # 1 个策略网络
self.trainer = TrainAlgo(...)      # 1 个训练器
self.buffer = SharedReplayBuffer(...)  # 1 个共享的经验池
```

**separated**：为每个智能体循环创建独立的 Policy 和 Trainer
```python
self.policy = []
self.trainer = []
self.buffer = []
for agent_id in range(self.num_agents):
    po = Policy(...)              # 每个 agent 一个策略
    tr = TrainAlgo(...)           # 每个 agent 一个训练器
    bu = SeparatedReplayBuffer(...)  # 每个 agent 一个经验池
    ...
```

#### 2. 动作采样（env_runner.py）

**shared**：一次前向传播，同时给所有智能体出动作
```python
value, action, ... = self.trainer.policy.get_actions(
    所有智能体的obs拼接在一起  # [env_num * agent_num, obs_dim]
)
```

**separated**：逐个智能体循环调用各自的策略
```python
for agent_id in range(self.num_agents):
    value, action, ... = self.trainer[agent_id].policy.get_actions(
        只给当前agent的obs      # [env_num, obs_dim]
    )
```

#### 3. 模型保存

**shared**：保存 1 个 actor + 1 个 critic
```
models/actor.pt
models/critic.pt
```

**separated**：每个智能体单独保存
```
models/actor_agent0.pt
models/critic_agent0.pt
models/actor_agent1.pt
models/critic_agent1.pt
...
```

---

### 什么时候用哪个？

| 场景 | 推荐模式 | 原因 |
|------|---------|------|
| **智能体完全相同**（如同质机器人、相同无人机） | `shared` | 参数共享相当于增加了样本量，训练更稳定、更快收敛 |
| **智能体角色不同**（如说话者-听众、追击者-逃跑者） | `separated` | 不同角色需要不同的策略，共享参数会互相干扰 |
| **观测空间/动作空间不同** | `separated` | 网络输入输出维度不同，无法共享 |

---

### 怎么切换？

在 `train/train.py` 中通过参数控制：

```python
if all_args.share_policy:
    from runner.shared.env_runner import EnvRunner as Runner
else:
    from runner.separated.env_runner import EnvRunner as Runner
```

命令行启动时加上 `--share_policy` 即可：

```bash
# 共享策略（所有智能体一样）
python train/train.py --share_policy

# 独立策略（每个智能体各自学）
python train/train.py --no-share_policy
```

> 注意：README 中提到 `simple_speaker_listener` 这种异质场景不能开 `share_policy`，否则会报错断言失败。