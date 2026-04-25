# active_masks 和  advantages_copy[buffer.active_masks[:-1] == 0.0] = np.nan
## 1. `active_masks` 是什么

`active_masks` 记录每个时间步每个智能体是否"还活着"（活跃），形状与 `masks` 完全相同：

| 维度 | 含义 |
|------|------|
| `episode_length + 1` | 时间步 |
| `n_rollout_threads` | 并行环境 |
| `num_agents` | 智能体数 |
| `1` | 标量值 |

| 值 | 含义 |
|----|------|
| `1.0` | 该智能体在该时间步仍然活跃 |
| `0.0` | 该智能体已死亡/不再参与 |

### 与 `masks` 的区别——这是最关键的

| | `masks` | `active_masks` |
|---|---|---|
| **作用范围** | 环境级别 | 智能体级别 |
| **结束含义** | 整个 episode 结束 | 该智能体死亡 |
| **什么时候变 0** | 所有智能体都结束了，或达到最大步数 | 该智能体死亡了 |
| **典型场景** | 两个智能体合作，环境说"这轮结束"时 `mask=0` | 两个智能体合作，一个死了另一个还在，死的 `active_mask=0`，活的 `active_mask=1` |

### 实际场景举例（MPE 环境）

两个智能体追捕目标，智能体 1 在第 5 步被击落：

```
时间步:  0  1  2  3  4  5  6  7  ...
                    ↑
              智能体1被击落

masks:        1  1  1  1  1  1  1  1  ...  (episode 整体还没结束)
active_masks[agent1]: 1  1  1  1  1  0  0  0  ...  (第5步后死亡)
active_masks[agent2]: 1  1  1  1  1  1  1  1  ...  (一直活跃)
```

---

## 2. 这段代码在做什么？

```python
advantages_copy = advantages.copy()
advantages_copy[buffer.active_masks[:-1] == 0.0] = np.nan
mean_advantages = np.nanmean(advantages_copy)
std_advantages = np.nanstd(advantages_copy)
advantages = (advantages - mean_advantages) / (std_advantages + 1e-5)
```

### 逐行拆解

#### 第 1-2 行：把死亡智能体的优势值标记为 NaN

```python
advantages_copy = advantages.copy()
advantages_copy[buffer.active_masks[:-1] == 0.0] = np.nan
```

- `advantages` 形状：`[episode_length, n_rollout_threads, num_agents, 1]`
- `buffer.active_masks[:-1]` 形状同样，取 `[:-1]` 是因为 `active_masks` 维度是 `episode_length+1`，前 `episode_length` 个时间步才有对应的 `advantages`
- 找到所有 `active_mask=0` 的位置（死亡智能体对应的优势），把对应位置的 `advantages_copy` 设成 `np.nan`
- 这样死亡的智能体贡献的优势值就被"标记排除"了

#### 第 3-4 行：只对活跃智能体计算统计量

```python
mean_advantages = np.nanmean(advantages_copy)
std_advantages = np.nanstd(advantages_copy)
```

- `np.nanmean` / `np.nanstd`：计算时**自动跳过 NaN 值**
- 所以均值和标准差**只来自还活着的智能体的优势值**
- 这防止了死亡智能体的"垃圾值"污染统计量

#### 第 5 行：标准化

```python
advantages = (advantages - mean_advantages) / (std_advantages + 1e-5)
```

- 对**原始** `advantages` 做标准化（减均值、除标准差）
- `+1e-5`：防止除以零
- 包括死亡智能体的优势值也会被标准化
- 但后续 PPO loss 计算中，死亡智能体的 loss 会被 `_use_policy_active_masks` 和 `_use_value_active_masks` 屏蔽掉

---

## 3. 为什么要做这个标准化？

### 标准化本身的目的

PPO 中广泛使用优势标准化。不标准化时：

```
优势值范围: [-100, -50, 0, 50, 100]  → PPO 的 min/max ratio 被正负样本拖偏
标准化后:   [-1.4, -0.7, 0, 0.7, 1.4]  → PPO 的 clip 范围（如 [-0.2, 0.2]）始终有效
```

稳定训练，确保 `imp_weights` 的 clip 操作始终有意义。

### `active_masks` 介入的必要性

**不排除死亡智能体的后果**：

- 智能体死亡后，优势值会变成无意义的数值（比如 GAE 计算中因 `active_masks=0` 导致的奇怪值）
- 这些值会拉偏均值和标准差
- 标准化后的优势值分布就会失真，影响所有智能体的更新

**排除死亡智能体后**：

- 均值和标准差只反映**存活智能体**的真实分布
- 标准化更准确
- PPO 的 clip 机制更有效

---

## 4. 完整流程串联

```
                            advantages 计算（GAE）之后
                                    │
                                    ▼
              复制一份 advantages_copy，把对应 active_mask=0
              的位置填成 np.nan
                                    │
                                    ▼
              np.nanmean / np.nanstd → 只算活跃智能体的统计量
                                    │
                                    ▼
              用这些统计量标准化所有 advantages（包括死亡的）
                                    │
                                    ▼
              PPO update 时，_use_policy_active_masks 和
              _use_value_active_masks 把死亡智能体的 loss 清零
```

---

## 5. 一句话总结

`active_masks` 标记每个智能体是否还活着，这段代码利用它**只用存活智能体的优势值计算均值和标准差**做标准化，防止死亡智能体的无意义值污染统计量。这是 MARL 中处理智能体异步死亡时的标准做法。