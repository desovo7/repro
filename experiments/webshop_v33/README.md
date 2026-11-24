# WebShop v3.3（目前最好的 WebShop 版本）

运行（Qwen/Qwen2.5-1.5B-Instruct，各自从头训练 150 轮，每轮 16 个任务 × 8 条轨迹）：

| 训练种子 | 运行 |
|---|---|
| 0 | `gradus-webshop-h800-s0-v33-20261113` |
| 1 | `gradus-webshop-h800-s1-v33-20261114` |
| 2 | `gradus-webshop-h800-s2-v33-20261114` |

规则是在种子 0 上开发的。方法冻结后，种子 1、2 各跑了一次，没有再做调整。
`webshop/` 下的九个运行模块与三个训练运行的冻结文件逐字节一致（`frozen_run/config.json` 的
`webshop_release.files`，`scripts/verify_snapshots.py` 会检查）。

## 做了什么

GRADUS 只改全败组（组内 8 条轨迹都没有完全成功）里动作的优势，其余照原生 GiGPO。
v3.3 的信用核心与 [WebShop R2 对齐版](../webshop_r2_aligned/README.md) 相同：

- `webshop/adapter.py` 从 WebShop 页面中提取状态（页面类型、价格是否超预算、每个要求选项的状态）；
- `webshop/r2_credit.py` 用 ALFWorld R2 的势能差计算逐步信用。

在此之上加了两层开关，完整取值见 `v33_config.json`。表中"默认"是对齐版的取值：

| 层 | 开关 | 默认 | v3.3 | 作用 |
|---|---|---|---|---|
| 通用 | `praise` | `any` | `progress` | 自身势能变化不为正的动作不加正信用 |
| 通用 | `gate_invalid_noop` | `false` | `true` | 单独识别格式错误和语义空操作，按下面两行处理 |
| 通用 | `noop_credit` | `gated` | `negative` | 合法的空操作按势能零参与比较，信用上限为 0 |
| 通用 | `format_credit` | `gated` | `negative` | 格式错误按合法动作估值，信用上限为 0 |
| 通用 | `gate_propagation` | `cut` | `pass` | 被门控的动作本身不得分，但不阻断更早动作的传播 |
| 结束 | `terminal_delta` | `none` | `outcome` | 从成功者常下单的"就绪"状态下单多一个名次；超时按所在状态计 |
| 结束 | `timeout_charge` | `decayed` | `state` | 停在终局状态上的每一步全额承担超时的批评 |
| 结束 | `episode_credit` | `none` | `outcome` | 全败组内，整条轨迹再按结局互比一次（组内居中，权重 1.0） |
| 其他 | `instruction_parser` | `v1` | `v2` | 修正 "... with color:" 这类指令的误解析 |
| 其他 | `state_abstraction` | `role` | `count` | 选项状态不区分是哪个角色 |

数值超参与 ALFWorld R2 相同：窗口 4、最少成功支持 3、里程碑比例 0.5、off-path 10、最少揭示 5、
搜索 ε 0.5、未排名权重 0.5、γ 0.98、λ 0.5、β 0.5、注入截断 ±5。

**为什么需要结束层。**
- WebShop 里智能体可以自己结束一局（下单），而买错和超时的环境奖励都是 0。
- 不对"不买"计价时，全败组里"停着不买"就成了同一状态下相对最好的动作，策略会学会放弃。早期版本 v3.2 第 6–15 轮的购买率掉到 0.06–0.07，就是这个原因。
- "只表扬进展"防止的也是同一件事：不把相对最好的停留动作当成正信用。

## 结果

固定开发面板：512 个任务，每个任务生成 3 次，温度 0.4，15 步，均取第 150 轮的检查点。

| 模型 | 成功率 | 任务得分 | 超时 |
|---|---:|---:|---:|
| 本地 GiGPO，种子 0 | 70.64% | 0.8399 | 3.71% |
| v3.3，种子 0 | **74.67%** | **0.8715** | 0.85% |
| v3.3，种子 1 | 69.14% | 0.8238 | 3.19% |
| v3.3，种子 2 | 71.42% | 0.8705 | 1.17% |
| v3.3，三个种子平均 | 71.74% ± 2.78 | 0.8553 ± 0.0273 | 1.74% |

配对差：先把每个任务的 3 次生成取平均，再在 512 个任务上做 10,000 次 bootstrap，给出 95% 区间：

| 对比 | 成功率 | 任务得分 | 超时 |
|---|---:|---:|---:|
| v3.3 种子 0 − GiGPO 种子 0 | +4.04 [+1.43, +6.71] | +3.17 [+0.99, +5.40] | −2.86 [−4.56, −1.30] |
| v3.3 三种子平均 − GiGPO 种子 0 | +1.11 [−1.02, +3.30] | +1.54 [−0.35, +3.50] | −1.97 [−3.58, −0.54] |

使用这些数字时请注意：

- 在这个面板上评测过的本地 GiGPO 只有种子 0。GiGPO 种子 1、2 已经训练完，但面板评测还没跑，所以按训练种子配对的三种子比较目前还没有。
- 这是开发用面板，v3.3 的规则在种子 0 上开发时用过它。
- 区间只覆盖任务和生成的随机性，不覆盖训练种子之间的差异（v3.3 三个种子的标准差是 2.78 个百分点）。

完整记录见 `results/panel_512x3_comparison.json`，其中还有对齐版和 polarity 续训的参照结果。

## 检查

在本目录执行：

```bash
python -m unittest webshop.test_webshop webshop.test_r2_aligned -q
python -m unittest test_v3 test_v31 test_v32 test_v33 test_intervention -q
```

需要 NumPy；没有 PyTorch 时，张量路径的测试会跳过。2026-11-24 在 macOS（NumPy 1.26.4，无 PyTorch）上运行的结果：

- `test_v3`、`test_v31`、`test_v32`、`test_v33`、`test_intervention` 分别 12、21、11、23、5 项，全部通过；
- 两组包内测试也全部通过（张量路径测试跳过）。

## 复用

训练入口是 `python -m webshop.entry CONFIG.json`，运行目录布局与对齐版相同：
`RUN/{webshop,source,data,config.json,launch.sh,environment.sh,monitor.py}`。

- `frozen_run/` 是种子 0 的原始配置和启动脚本，保留了 H800 上的原始路径。
- `frozen_run/seeds/` 是种子 1、2 的配置。与种子 0 相比，只有种子、运行身份、路径和哈希不同；方法段和代码清单完全相同。
- 在新机器上使用时，要先改路径，再重新计算配置、代码和数据的哈希。`webshop/entry.py` 会拒绝过期的清单。
- 检查点保留规则：验证成绩最好的 3 个、最新的完整检查点，以及固定的诊断轮次 115、135、140、145。
