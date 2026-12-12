# 腕部完整阻尼状态诊断实验 V1

本实验复用 `wrist_module_recheck_v1` 的真实 Panda/MuJoCo 腕部模型，新增完整状态诊断和序贯测试选择。原实验文件不修改。不是 CGX-2.0 主实验的替代实现，也不是原“两次跟踪超标确认”结果的复现。

## 研究问题和范围

判断 **均正常 / 仅关节 5 高阻尼 / 仅关节 7 高阻尼 / 两者高阻尼**。尽量在有限测试时间内作出正确的完整诊断，并记录规划耗时。到达模型联合置信度阈值才输出状态；否则保留“未确定”。这里“正常”仅指两个目标关节在基础阻尼范围，不代表整台机器所有可能故障均被排除。

保持原设置：案例先验 `[0.12,0.42,0.42,0.04]`，基础阻尼 `[0.75,1.35]`，高阻尼 `[3.25,5.5]`，原控制器、噪声、独立重置、轨迹及计费。任务从性能超标确认改为内部阻尼状态诊断，不能沿用原实验的确认率作为本实验准确率。

第一版动作库是原 54 轨迹的明确子集：低速双轴探测 `LOW_PROBE`（2.5 s）、`fast_000`（4.5 s）、`fast_090`（4.5 s）。全部方法都有相同动作和重复测试权限。静止检查 2 s 计入总预算，其无信息记录不用于后验。使用半秒整数单位，严格按路径计费。2 s 预算可用于 prior-only 对照。测试预算不含 CPU 时间，另报采集+规划+诊断的串行时间。

## 共同诊断器与停止

训练物理案例分别作为固定潜变量原型；每个原型通过独立重置重复测量，拟合离散观测似然。probe 使用两关节速度-误差斜率，joint5/7 使用两关节完整窗口 RMS。每一维只在训练集上确定三分位切点，形成最多 9 个观测类别；每格 Dirichlet 平滑默认 0.25。四类先验按原场景给定，各类内部原型等权。

每次实际观测只更新原型后验，随后聚合四类概率。保留固定原型有助于表达同一案例阻尼引起的跨测试关联；模型仍是假设“给定原型后，每次重置独立”的粗略有限近似，有限重复次数和分箱会造成模型误差。不得称为真实物理模型的精确后验。此处需要训练集拟合概率模型，但不训练神经网络。

默认停止阈值为 0.95，是四种完整状态中的最大联合后验。并非“某关节异常概率”，也不代表已保证 95% 实际准确率。单独验证集报告可靠性分箱、条件准确率和 Wilson 区间。当前版本不自动校准/调阈值；若验证不可靠，必须开发新版本并使用新的最终测试集，不根据测试表现调参。原“两次 RMS 超标”不是本协议的停止条件。

## 选择算法

| key | 实现 |
|---|---|
| `rule` | 继承原探测→按斜率选轴→重复该轴的采集顺序，但用共同新诊断器和早停；三步后弃权 |
| `fixed` | 枚举所有预算内预定动作序列，拟合有限模型内最优；允许与自适应相同的置信度早停，不能改后续动作顺序 |
| `greedy_ig` | 最大化四类预期熵下降/测试秒数；信息目标对照 |
| `greedy_confirmation` | 最大化一步后正确高置信输出的期望收益减时间惩罚；平局用 IG/秒 |
| `depth2` | 两步条件决策枚举，执行一步后重新规划；深度末端未到阈值价值为零，平局用 IG/成本 |
| `exact` | 整个剩余预算的有限模型 DP，观测与动作全分支，无信念舍入或抽样 |

确认目标：`期望正确且达到阈值的完整状态输出 - lambda × 采集秒数`，默认 lambda=0.001。达到停止阈值时的条件期望正确收益等于最大类别后验，不是无条件奖励 1。失败/未确定收益为零。原始正确率和耗时仍分别报告，不只报加权收益。共同静止成本是所有方法相同的常数，不影响规划排序。

`exact` 和 `fixed` 只有在完整搜索结束时才叫“拟合有限模型内最优”，不是 MuJoCo 的全局理论上限。搜索有节点数和墙钟限制，超限记 `planning_limit`，不偷偷换算法、不把中间值叫最优。`depth2` 与单步方法为有限深度启发式，可能在当前视野内收益非正时依赖信息启发继续测试。`exact`/`fixed` 可直接弃权。上述方法不是保证性能递增的排名。

`reference` 阶段计算同模型、同目标的最优自适应与最优预定序列价值之差；任一搜索超限时 gap=null。小手算单元测试有严格可验证的正 adaptivity gap。物理测试结果可能与有限模型预测不一致。

## 安装和运行

Python 3.10+ 可运行纯逻辑测试；物理执行需要 numpy、mujoco、networkx。可在隔离环境安装 `requirements.txt`。本次集成检查使用已有 Python 3.12、NumPy 1.26.4、MuJoCo 3.3.3、NetworkX 3.3，和原 README 的 MuJoCo 4.0.1 环境不同，不能声称逐位复现原结果。每个 run 冻结实际环境版本和源文件哈希。

Panda 来自原 README 指定的 mujoco_menagerie 提交：
`370c43965323c0944b433b202aac5058b5f907a9`，使用其中 `franka_emika_panda` 文件夹。
资源地址：https://github.com/google-deepmind/mujoco_menagerie/tree/370c43965323c0944b433b202aac5058b5f907a9/franka_emika_panda
默认检查 git 提交和目录未修改。无 git 元数据的已核对资产可用 `--allow-unverified-asset`，该状态会明确记录，不作为已验证来源。

从 `experiments/commissioning_generalization` 运行；运行输出必须在源码目录外：

```bash
export PYTHONPATH=.:src
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# 使用你的环境 Python、指定资产位置及新的输出目录
PYTHON=/path/to/venv/bin/python
RUN=/absolute/external/wrist-diagnosis-run
ASSET=/absolute/mujoco_menagerie/franka_emika_panda

"$PYTHON" -m wrist_diagnosis_v1.runner init --run-root "$RUN" --asset-dir "$ASSET"
"$PYTHON" -m wrist_diagnosis_v1.runner collect --run-root "$RUN" --split train
"$PYTHON" -m wrist_diagnosis_v1.runner fit --run-root "$RUN"
"$PYTHON" -m wrist_diagnosis_v1.runner collect --run-root "$RUN" --split validation
"$PYTHON" -m wrist_diagnosis_v1.runner evaluate --run-root "$RUN" --split validation
"$PYTHON" -m wrist_diagnosis_v1.runner reference --run-root "$RUN"
"$PYTHON" -m wrist_diagnosis_v1.runner seal --run-root "$RUN"
"$PYTHON" -m wrist_diagnosis_v1.runner collect --run-root "$RUN" --split test
"$PYTHON" -m wrist_diagnosis_v1.runner evaluate --run-root "$RUN" --split test
```

默认 128 训练、128 验证、320 测试案例，每个动作每案例 8 次独立重置，预算 13.5/20 s。默认不启用代价较高的 `exact`，可在 init 添加 `--methods rule fixed greedy_ig greedy_confirmation depth2 exact`。所有方法在 init 前选定。搜索每次默认最多 200000 节点/10 秒，超限会保留，可能很多，不能据此比较精确最优的收益。20 s 的精确枚举尤其可能不可行。完整实验可能耗时较长；先冒烟再运行。

技术冒烟配置：`--smoke --train-cases 16 --validation-cases 8 --test-cases 8 --repeats 4 --budgets 9 13.5 --max-nodes 10000 --timeout 0.5`。小样本结论仅限代码可运行，尤其双异常案例很少，不能用于置信度可靠性或算法优劣结论。

也可用 `bash wrist_diagnosis_v1/run_experiment.sh /absolute/venv/bin/python /absolute/asset /absolute/new/run` 一次运行所有阶段；末尾可追加上述 init 参数。已有运行的恢复请按阶段命令执行。

原始轨迹保存在外部 run/raw。案例库预先执行所有动作和允许的重复次数，以便配对比较；算法只通过 acquire(action) 取得对应动作的下一条观测。未采集记录、真实阻尼、案例种子和标签不进入选择器。重复次数使用独立噪声流；不同方法的相同动作和出现次数使用同一潜在结果。因为原 Plant 每次独立重置，且采集不改变未来阻尼，这种配对回放适用；不适用于会改变物理参数或依赖上一次末状态的新动作。

记录全部物理建库成本，另记录每个策略实际选择的路径成本。两者不能混为实验总成本。进度 jsonl 支持继续已完成案例；中断中的案例会重新采集。partial 文件不作为完整 split。发生物理失败的案例保留；训练失败会阻止拟合，评估失败保留为未确定。接触事件使对应试验不安全，关节越界/非有限值由原 Plant 检查；力矩饱和计数保留但不自行改成新的失败标准。

## 输出

- protocol.json：源代码、环境、资产哈希，种子范围、动作成本、预算与阈值；创建后禁止改变。
- train/validation/test-bank.json：私有案例库、原始轨迹索引和建库耗时。
- model.json：只在训练数据拟合的冻结概率模型。
- validation-results.json：独立验证、可靠性分箱和错误情况。
- seal.json：测试前冻结模型、协议与验证结果哈希。没有 seal 不允许采集测试集。
- test-results.json：每案例每方法逐步观测、后验、动作、成本、状态，完整混淆矩阵及可靠性。
- test-summary.csv / test-report.md：可读表格；所有失败/弃权保留在分母。
- finite-reference.json：有限模型价值与 gap，超限明确标 null。

主指标包括全样本正确完整输出率、输出覆盖率、错误输出率、未确定比例、输出条件正确率、对数损失、Brier 分数、采集/规划/诊断及串行时间。报告四种状态混淆矩阵（另有未确定列），避免多数类掩盖双异常。

## 测试

```bash
python -m unittest wrist_diagnosis_v1.test_experiment -v
```

测试涵盖手算贝叶斯更新、精确自适应与固定序列的可手算差距、全状态而非单关节停止、预算、独立噪声、隐藏标签污染不改变决策、搜索超限、分割隔离及未确定计分。新增协议的测试与原主实验 08_ACCEPTANCE_TESTS 中适用的信息边界/预算/有限参考/失败保留规则对应；未声称通过整个 CGX 主实验验收。

MCTS、自动置信度校准、更多轨迹、修复、跨拓扑泛化不属于本版本。下一步先检查正式验证集置信度可靠性，再决定是否需要更细的概率模型或更复杂的选择器。
