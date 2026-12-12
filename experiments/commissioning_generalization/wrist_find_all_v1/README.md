# 原三关节多异常实验：新增“找全”指标

## 锁定目标

原成功：至少取得一个关节的两次超标证据。
新成功：取得该案例在完整候选结果库中所有可确认关节的两次超标证据。
不是阻尼分类；不使用置信度替代实际复测，不要求找到结果库无法确认的阻尼异常。
每次超标仍为完整四秒窗口 RMS > 1.25°，必须有两次独立重置的证据。
目标只针对已采集25轨迹有限结果库，不是物理上所有可能动作的真值。

保留原两轮结果库的配对语义：第一轮任一轨迹与第二轮任一轨迹可组成证据对，和原625个固定轨迹对对照一致。目标掩码为第一轮超标关节并集与第二轮并集的交集。
同一轨迹重复两次仍然合法；不把同一条缓存记录重复使用当新证据。

## 原实验不变

原三关节、多异常和噪声模块逐文件保留，不覆盖原运行目录。
本模块只读取已有物理结果，默认仍13.5秒（静止2+粗测2.5+两次复测4.5）。
动作库、控制器、噪声、故障组合、已有数据都不变。它是现有案例的新指标分析，不是新独立物理验证。
每个案例的注入标签只用于事后分组；标签、完整候选库、目标掩码不进入选择器。

## 对照

- raw：沿用探测最大斜率选轴。增加预算时，继续测尚未确认且未测试过的单轴，依次按探测斜率排序。
- normalized：同上，使用原qualification.json的源场景归一化基线和比例，不重新拟合。
- fixed_scan：预定按J5、J6、J7顺序，各测两次；不按案例改变顺序。
- fixed_pair_reference：仅13.5秒，枚举原25×25=625种固定轨迹对，按“非空目标找全数”最大选择全体案例共用的一对。是事后最优强参考，不是可部署或训练好的算法。另按原“找到一个”目标重算旧fixed指标，不能混用两个最优对。

三种可执行规则有相同合法动作库，但当前规则只选择单轴动作，和旧自适应规则一样。这不是所有自适应算法的上限。
选择/推理耗时单独记录；事后最优固定对搜索耗时不是在线规划耗时。
所有方法均可在已实际确认全部3个关节时停止；不能在达到隐藏目标集合时偷看答案早停。
raw/normalized若没有剩余未确认单轴可测则结束，报告rule_exhausted，不声称已证明找全。

## 指标

- complete_count：非空目标案例中的找全数。
- complete_over_all：找全数/全部案例；空目标不算成功，失败保留分母。
- complete_given_nonempty：找全数/已知非空目标案例；明确排除空目标和目标未知的失败案例。
- joint_coverage：实际确认关节数/候选库可确认关节数。
- any_count：保留原找到一个指标。
- 空目标、物理失败分别计数；按注入组合和可确认关节数量分组报告。
- 物理失败的路径时长无法从旧失败记录可靠重建，记null；平均采集时间只基于已知时长案例，并报告timing_available_cases，不伪造耗时。
- 空目标不是“已经证明全部正常”，程序不输出正常诊断。

## UCloud（无需安装依赖、无需再跑MuJoCo）

将新ZIP放到/work/Wrist，解压到独立目录：

```bash
cd /work/Wrist
unzip wrist_multifault_find_all_code.zip -d multifault-find-all-v1
cd /work/Wrist/multifault-find-all-v1
bash run_find_all.sh
```

默认读取 /work/Wrist/runs/three-joint-multifault-01/cases.jsonl，及同目录qualification.json、protocol.json。
输出 /work/Wrist/runs/multifault-find-all-01，必须是新目录。
若原案例库位于其他位置：

```bash
bash run_find_all.sh /实际路径/cases.jsonl
```

脚本只用Python标准库，默认用python3，可用PYTHON_BIN覆盖；OUT_DIR可指定新输出目录。
报告legacy_check用于核对原218/256和128/256，实际数值由你的银行文件计算，不硬编码。
输出report.md、summary.json、results.json、protocol.json。最后一个记录输入与代码哈希。

默认不增加预算。以后确认要扩展预算，可显式执行：

```bash
OUT_DIR=/work/Wrist/runs/multifault-find-all-budget-01 bash run_find_all.sh /work/Wrist/runs/three-joint-multifault-01/cases.jsonl --budgets 13.5 22.5 31.5
```

扩展预算是新增条件，分别标注，不替换13.5秒结果。它使用已有不同轨迹的独立重置记录，并非凭空生成新测量。
原模块依赖原项目的cgx/payload/MuJoCo；本包的新分析模块独立可运行。
仅运行逻辑测试；本机未执行物理实验或替用户运行真实案例分析。
