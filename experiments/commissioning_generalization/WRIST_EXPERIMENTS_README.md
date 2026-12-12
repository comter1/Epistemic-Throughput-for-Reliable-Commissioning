# 腕部实验代码总索引（截至2026-12-12）

这里汇总本轮实际尝试过的腕部实验源码、分析脚本和UCloud启动脚本。原实验分支与已有模块保留，新增模块按实验分开。

**详细结果与原交付ZIP/结果图名称见 [WRIST_EXPERIMENT_RESULTS.md](WRIST_EXPERIMENT_RESULTS.md)。**

## 实验与运行入口

所有下述路径相对于 `experiments/commissioning_generalization`。先进入该目录并设置 `PYTHONPATH=.:src`；shell脚本会自行设置。
表中命令是入口说明，不表示所有实验应依次重跑。数据、Panda资产和各阶段先决条件见对应目录说明。

| 实验 | 源码目录 | 入口 | 已有结果 |
|---|---|---|---|
| E01 | [wrist_module_recheck_v1](wrist_module_recheck_v1/) | `python -m wrist_module_recheck_v1.screen --help` | 276/320对149/320；166/192对97/192 |
| E02 | [wrist_diagnosis_v1](wrist_diagnosis_v1/) | `python -m wrist_diagnosis_v1.runner --help` | 128例验证：84/87/82/85/94/94正确 |
| E03 | [wrist_probe_frozen_v1](wrist_probe_frozen_v1/) | `python wrist_probe_frozen_v1/frozen_test.py --help` | 新320例全部正确，4.5秒 |
| E04 | [wrist_three_joint_pilot](wrist_three_joint_pilot/) | `python -m wrist_three_joint_pilot.run --help` | 82/96对事后固定35/96 |
| E05 | [wrist_noise_pilot](wrist_noise_pilot/) | `python -m wrist_noise_pilot.run --help` | 四档均106/128，事后固定44/128 |
| E06 | [wrist_multifault_pilot](wrist_multifault_pilot/) | `python -m wrist_multifault_pilot.run --help` | 218/256对128/256 |
| E07 | [wrist_complete_damping_v1](wrist_complete_damping_v1/) | `bash run_complete_damping.sh` | 粗测即256/256，各策略4.5秒结束 |
| E08/E09 | [wrist_find_all_v1](wrist_find_all_v1/) | `bash run_find_all.sh / bash run_ceiling_audit.sh` | 找全105/256；当前库上限126/256 |
| E10 | [wrist_selector_learning_v1](wrist_selector_learning_v1/) | `bash run_selector_learning.sh` | RF117/256，梯度提升119/256；库上限120 |
| E11 | [wrist_phase1_v1](wrist_phase1_v1/) | `bash run_phase1.sh` | 粗测128/128；后续预算扫描未启动 |
| E12 | [wrist_probe_duration_v1](wrist_probe_duration_v1/) | `bash run_probe_duration.sh` | 0.75/1/1.5/2.5秒均128/128 |
| E13 | [wrist_damping_severity_v1](wrist_damping_severity_v1/) | `bash run_damping_severity.sh` | 四档简单阈值均128/128 |
| E14/E15 | [wrist_friction_screen_v1](wrist_friction_screen_v1/) | `bash run_friction_screen.sh [--stage followup]` | f1粗测基线不饱和；单次复测有帮助 |
| E16 | [wrist_friction_adaptive_v1](wrist_friction_adaptive_v1/) | `bash run_friction_adaptive.sh` | Plan-Once235/256，Adaptive236/256；无显著优势 |

## 先看清评价任务

- E01/E04/E05/E06：同一关节两次RMS超过1.25°，确认至少一个性能超标关节；不是完整阻尼分类。
- E08/E09/E10：找全当前有限候选结果库可确认的超标关节；空目标不算成功。
- E02/E03/E07/E11至E16：判断实际注入的阻尼异常集合；正常集合也属于有效答案。E02/E03只有J5/J7，后期为J5/J6/J7。
- 原fixed不根据当前粗测选择；当前Plan-Once利用粗测选好整段计划，仍使用复测结果做诊断；当前Adaptive在第一条复测后可改第二条。
- E16约92%是强制分类正确率，置信度输出均为0；235对236没有证明Adaptive显著更优。

## 最新直接对照怎么运行

```bash
cd experiments/commissioning_generalization
bash run_friction_adaptive.sh
```

默认使用CPU环境 `/work/Wrist/phase1-venv/bin/python`、资产 `/work/Wrist/mujoco_menagerie/franka_emika_panda`。
本阶段必须有已完成followup的源目录 `/work/Wrist/runs/friction-screen-01`（训练、验证完整库及封存文件）。这些大体积物理数据不在Git中。
`SOURCE_RUN`、`OUT_DIR`、`ASSET_DIR`、`PYTHON_BIN`可通过环境变量覆盖。新测试默认256例，结果目录 `/work/Wrist/runs/friction-adaptive-01`。

```bash
SOURCE_RUN=/path/to/friction-screen-01 OUT_DIR=/path/to/new-run \
ASSET_DIR=/path/to/franka_emika_panda PYTHON_BIN=/path/to/venv/bin/python \
bash run_friction_adaptive.sh
```

环境创建脚本为 `setup_phase1_env.sh`（后期概率实验）和 `setup_selector_env.sh`（早期学习选择器）；先查看脚本再按自己的路径执行。旧实验的依赖/入口以各目录README为准。
已有结果目录不能用于改代码后的新实验，否则封存校验会拒绝。新分支只添加代码和索引，不重算物理结果。

## 文件级对应表

测试文件是软件检查，不是物理研究结果。数据/模型文件仅保留E03运行所需的冻结阈值与协议；不提交原始轨迹、缓存、虚拟环境、重复ZIP或个人下载目录。
原网关和共享物理依赖本来就在基分支中，列出用于说明依赖，不表示新做了这些实验。

### E01 原J5/J7性能超标确认

| 文件 | 用途 |
|---|---|
| [README.md](wrist_module_recheck_v1/README.md) | 该实验设置、运行与解释 |
| [__init__.py](wrist_module_recheck_v1/__init__.py) | Python包入口 |
| [screen.py](wrist_module_recheck_v1/screen.py) | 原场景生成、冻结和对照评估 |
| [wrist.py](wrist_module_recheck_v1/wrist.py) | 原腕部动作与物理场景 |

### E02 两关节完整阻尼诊断与六种选择算法

| 文件 | 用途 |
|---|---|
| [README.md](wrist_diagnosis_v1/README.md) | 该实验设置、运行与解释 |
| [__init__.py](wrist_diagnosis_v1/__init__.py) | Python包入口 |
| [core.py](wrist_diagnosis_v1/core.py) | 该实验核心推断/评分定义 |
| [evaluation.py](wrist_diagnosis_v1/evaluation.py) | 策略评估与结果汇总 |
| [physical.py](wrist_diagnosis_v1/physical.py) | 物理模型接入与案例采集 |
| [planning.py](wrist_diagnosis_v1/planning.py) | 轨迹选择/规划与执行 |
| [requirements.txt](wrist_diagnosis_v1/requirements.txt) | 环境依赖 |
| [run_experiment.sh](wrist_diagnosis_v1/run_experiment.sh) | 早期完整诊断分阶段启动脚本 |
| [runner.py](wrist_diagnosis_v1/runner.py) | 分阶段实验命令入口 |
| [test_experiment.py](wrist_diagnosis_v1/test_experiment.py) | 软件测试：E02 两关节完整阻尼诊断与六种选择算法 |

### E03 连续粗测阈值冻结基线

| 文件 | 用途 |
|---|---|
| [FROZEN_README.md](wrist_probe_frozen_v1/FROZEN_README.md) | 冻结基线的复现说明 |
| [audit/model.json](wrist_probe_frozen_v1/audit/model.json) | E03已冻结阈值模型（非新测试拟合） |
| [frozen_protocol.json](wrist_probe_frozen_v1/frozen_protocol.json) | 冻结源代码/模型/资产哈希与测试协议 |
| [frozen_test.py](wrist_probe_frozen_v1/frozen_test.py) | 冻结阈值的新案例评估 |
| [probe_baseline.py](wrist_probe_frozen_v1/probe_baseline.py) | 连续粗测阈值拟合/检查 |

### E04 J5/J6/J7三关节扩展

| 文件 | 用途 |
|---|---|
| [README.md](wrist_three_joint_pilot/README.md) | 该实验设置、运行与解释 |
| [__init__.py](wrist_three_joint_pilot/__init__.py) | Python包入口 |
| [audit.py](wrist_three_joint_pilot/audit.py) | 已有结果库可行性/上限分析 |
| [plant.py](wrist_three_joint_pilot/plant.py) | 本阶段物理控制/观测实现 |
| [run.py](wrist_three_joint_pilot/run.py) | 实验采集/评估主入口 |

### E05 粗测噪声1/2/4/8倍

| 文件 | 用途 |
|---|---|
| [README.md](wrist_noise_pilot/README.md) | 该实验设置、运行与解释 |
| [__init__.py](wrist_noise_pilot/__init__.py) | Python包入口 |
| [plant.py](wrist_noise_pilot/plant.py) | 本阶段物理控制/观测实现 |
| [run.py](wrist_noise_pilot/run.py) | 实验采集/评估主入口 |

### E06 正常及同时多关节异常

| 文件 | 用途 |
|---|---|
| [README.md](wrist_multifault_pilot/README.md) | 该实验设置、运行与解释 |
| [__init__.py](wrist_multifault_pilot/__init__.py) | Python包入口 |
| [code_checks.json](wrist_multifault_pilot/code_checks.json) | 本实验支持文件 |
| [plant.py](wrist_multifault_pilot/plant.py) | 本阶段物理控制/观测实现 |
| [run.py](wrist_multifault_pilot/run.py) | 实验采集/评估主入口 |

### E07 三关节完整阻尼分类初版

| 文件 | 用途 |
|---|---|
| [README.md](wrist_complete_damping_v1/README.md) | 该实验设置、运行与解释 |
| [__init__.py](wrist_complete_damping_v1/__init__.py) | Python包入口 |
| [core.py](wrist_complete_damping_v1/core.py) | 该实验核心推断/评分定义 |
| [run.py](wrist_complete_damping_v1/run.py) | 实验采集/评估主入口 |
| [test_core.py](wrist_complete_damping_v1/test_core.py) | 软件测试：E07 三关节完整阻尼分类初版 |

### E08 找全有限库超标证据；E09 625轨迹对上限审计

| 文件 | 用途 |
|---|---|
| [AUDIT_README.md](wrist_find_all_v1/AUDIT_README.md) | 结果库上限审计说明 |
| [README.md](wrist_find_all_v1/README.md) | 该实验设置、运行与解释 |
| [__init__.py](wrist_find_all_v1/__init__.py) | Python包入口 |
| [audit.py](wrist_find_all_v1/audit.py) | 已有结果库可行性/上限分析 |
| [core.py](wrist_find_all_v1/core.py) | 该实验核心推断/评分定义 |
| [run.py](wrist_find_all_v1/run.py) | 实验采集/评估主入口 |
| [test_audit.py](wrist_find_all_v1/test_audit.py) | 软件测试：E08 找全有限库超标证据；E09 625轨迹对上限审计 |
| [test_core.py](wrist_find_all_v1/test_core.py) | 软件测试：E08 找全有限库超标证据；E09 625轨迹对上限审计 |

### E10 学习粗测后轨迹对选择器

| 文件 | 用途 |
|---|---|
| [README.md](wrist_selector_learning_v1/README.md) | 该实验设置、运行与解释 |
| [__init__.py](wrist_selector_learning_v1/__init__.py) | Python包入口 |
| [learning.py](wrist_selector_learning_v1/learning.py) | 学习选择器训练与预测 |
| [physical.py](wrist_selector_learning_v1/physical.py) | 物理模型接入与案例采集 |
| [requirements.txt](wrist_selector_learning_v1/requirements.txt) | 环境依赖 |
| [run.py](wrist_selector_learning_v1/run.py) | 实验采集/评估主入口 |
| [selection.py](wrist_selector_learning_v1/selection.py) | 候选轨迹对选择规则 |
| [test_learning.py](wrist_selector_learning_v1/test_learning.py) | 软件测试：E10 学习粗测后轨迹对选择器 |

### E11 完整故障诊断粗测检查；B=2…6扫描代码未形成正式结果

| 文件 | 用途 |
|---|---|
| [README.md](wrist_phase1_v1/README.md) | 该实验设置、运行与解释 |
| [__init__.py](wrist_phase1_v1/__init__.py) | Python包入口 |
| [data.py](wrist_phase1_v1/data.py) | 数据采集、缓存与观测接口 |
| [model.py](wrist_phase1_v1/model.py) | 共同概率诊断模型与校准 |
| [planning.py](wrist_phase1_v1/planning.py) | 轨迹选择/规划与执行 |
| [reporting.py](wrist_phase1_v1/reporting.py) | 指标统计及报告/绘图 |
| [requirements.txt](wrist_phase1_v1/requirements.txt) | 环境依赖 |
| [run.py](wrist_phase1_v1/run.py) | 实验采集/评估主入口 |
| [test_phase1.py](wrist_phase1_v1/test_phase1.py) | 软件测试：E11 完整故障诊断粗测检查；B=2…6扫描代码未形成正式结果 |

### E12 粗测时长筛查

| 文件 | 用途 |
|---|---|
| [README.md](wrist_probe_duration_v1/README.md) | 该实验设置、运行与解释 |
| [__init__.py](wrist_probe_duration_v1/__init__.py) | Python包入口 |
| [analysis.py](wrist_probe_duration_v1/analysis.py) | 筛查和复测结果分析 |
| [data.py](wrist_probe_duration_v1/data.py) | 数据采集、缓存与观测接口 |
| [run.py](wrist_probe_duration_v1/run.py) | 实验采集/评估主入口 |
| [test_screen.py](wrist_probe_duration_v1/test_screen.py) | 软件测试：E12 粗测时长筛查 |

### E13 较轻阻尼异常筛查

| 文件 | 用途 |
|---|---|
| [README.md](wrist_damping_severity_v1/README.md) | 该实验设置、运行与解释 |
| [__init__.py](wrist_damping_severity_v1/__init__.py) | Python包入口 |
| [analysis.py](wrist_damping_severity_v1/analysis.py) | 筛查和复测结果分析 |
| [data.py](wrist_damping_severity_v1/data.py) | 数据采集、缓存与观测接口 |
| [run.py](wrist_damping_severity_v1/run.py) | 实验采集/评估主入口 |
| [test_screen.py](wrist_damping_severity_v1/test_screen.py) | 软件测试：E13 较轻阻尼异常筛查 |

### E14 未知干摩擦筛查；E15 单次复测信息价值

| 文件 | 用途 |
|---|---|
| [README.md](wrist_friction_screen_v1/README.md) | 该实验设置、运行与解释 |
| [__init__.py](wrist_friction_screen_v1/__init__.py) | Python包入口 |
| [analysis.py](wrist_friction_screen_v1/analysis.py) | 筛查和复测结果分析 |
| [baseline.py](wrist_friction_screen_v1/baseline.py) | 随机森林粗测诊断基线 |
| [data.py](wrist_friction_screen_v1/data.py) | 数据采集、缓存与观测接口 |
| [run.py](wrist_friction_screen_v1/run.py) | 实验采集/评估主入口 |
| [test_screen.py](wrist_friction_screen_v1/test_screen.py) | 软件测试：E14 未知干摩擦筛查；E15 单次复测信息价值 |

### E16 最新两次复测Plan-Once与Adaptive直接对照

| 文件 | 用途 |
|---|---|
| [README.md](wrist_friction_adaptive_v1/README.md) | 该实验设置、运行与解释 |
| [__init__.py](wrist_friction_adaptive_v1/__init__.py) | Python包入口 |
| [data.py](wrist_friction_adaptive_v1/data.py) | 数据采集、缓存与观测接口 |
| [planning.py](wrist_friction_adaptive_v1/planning.py) | 轨迹选择/规划与执行 |
| [reporting.py](wrist_friction_adaptive_v1/reporting.py) | 指标统计及报告/绘图 |
| [run.py](wrist_friction_adaptive_v1/run.py) | 实验采集/评估主入口 |
| [test_experiment.py](wrist_friction_adaptive_v1/test_experiment.py) | 软件测试：E16 最新两次复测Plan-Once与Adaptive直接对照 |

### E01/E05/E06汇报绘图；E11粗测分离只读分析

| 文件 | 用途 |
|---|---|
| [plot_results.py](wrist_analysis_tools/plot_results.py) | E01/E05/E06四张汇报图生成脚本 |
| [probe_separation.py](wrist_analysis_tools/probe_separation.py) | E11已封存数据分离程度分析；--source ZIP --out 目录 |

### 原网关实验背景（未开展后续新实验）

| 文件 | 用途 |
|---|---|
| [README.md](feedback_gateway_recheck_v1/README.md) | 该实验设置、运行与解释 |
| [__init__.py](feedback_gateway_recheck_v1/__init__.py) | Python包入口 |
| [experiment.py](feedback_gateway_recheck_v1/experiment.py) | 原网关实验入口 |
| [scenario.py](feedback_gateway_recheck_v1/scenario.py) | Real Panda executions and observable evidence for a gateway upgrade. |

### 启动与共享依赖

| 文件/目录 | 对应实验/用途 |
|---|---|
| [run_ceiling_audit.sh](run_ceiling_audit.sh) | E09 |
| [run_complete_damping.sh](run_complete_damping.sh) | E07 |
| [run_damping_severity.sh](run_damping_severity.sh) | E13 |
| [run_find_all.sh](run_find_all.sh) | E08 |
| [run_phase1.sh](run_phase1.sh) | E11 |
| [run_probe_duration.sh](run_probe_duration.sh) | E12 |
| [run_selector_learning.sh](run_selector_learning.sh) | E10 |
| [run_friction_screen.sh](run_friction_screen.sh) | E14/E15 |
| [run_friction_adaptive.sh](run_friction_adaptive.sh) | E16 |
| [setup_phase1_env.sh](setup_phase1_env.sh) | E11–E16 CPU依赖环境 |
| [setup_selector_env.sh](setup_selector_env.sh) | E10 CPU依赖环境 |
| [payload_change_v1/physics.py](payload_change_v1/physics.py) | 共享Panda模型和名义动力学；继承原代码 |
| [src/cgx](src/cgx/) | 原系统、HOME姿态及运行依赖；不是本轮新泛化实验 |
| [WRIST_EXPERIMENT_RESULTS.md](WRIST_EXPERIMENT_RESULTS.md) | 16项实验的结果、历史ZIP名与图名 |
| [WRIST_CODE_MANIFEST.json](WRIST_CODE_MANIFEST.json) | 本次汇总新增文件SHA256，用于检查源代码完整性 |

## 本次归档范围和验证

保持原已交付科学实现。仅将E11只读分离分析脚本的个人绝对输入路径改为 `--source` / `--out` 参数，计算公式不变；E03冻结脚本和模型按原字节保留以满足其哈希校验。
`wrist_analysis_tools/plot_results.py`使用外部结果文件生成图，图名在结果清单中注明；本次不会重新生成或伪造研究结果。
软件检查与静态编译记录见本次提交说明。未运行新的MuJoCo物理实验。B=2…6完整扫描、阶段分配、跨场景泛化与最新逐案例动作诊断仍不应写成已完成。
