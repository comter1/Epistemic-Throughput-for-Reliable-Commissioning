# 新增：13.5秒候选库找全上限检查

只新增audit.py、test_audit.py、此说明及启动脚本；先前程序与原实验模块不变。
预算仍13.5秒，阈值仍1.25°，目标仍是找全候选库可取得重复超标证据的关节。

逐案例枚举25×25=625种两轮轨迹对，判断是否有一对覆盖整个目标集合。
这不同于全体案例只能用同一对的最佳固定参考：它是事后知道完整结果的逐案例上限，不是可执行策略。
分开报告：规则已找全、存在可行对但规则没选中、没有可行对、空目标、失败。
进一步区分重复同一轨迹可行或必须混合轨迹，并提供每案例可行轨迹对。
没有可行对只说明当前记录库在当前预算内不够，不能证明任何其他动作/未来重采样都不行。

上传新ZIP到/work/Wrist后：

```bash
cd /work/Wrist
unzip wrist_multifault_find_all_audit_code.zip -d multifault-find-all-audit-v1
cd /work/Wrist/multifault-find-all-audit-v1
bash run_ceiling_audit.sh
```

默认读取原物理库 /work/Wrist/runs/three-joint-multifault-01/cases.jsonl，
及已有分析目录 /work/Wrist/runs/multifault-find-all-01 中的results.json和protocol.json。
校验输入哈希、逐案例确认结果、预算、轨迹数量，任何不一致直接报错，不混用其他运行。
输出 /work/Wrist/runs/multifault-find-all-ceiling-01，必须不存在。

自定义路径：
```bash
OUT_DIR=/work/Wrist/runs/另一个新目录 bash run_ceiling_audit.sh /原物理库/cases.jsonl /已有找全分析目录
```

只用Python标准库，无需安装依赖，不重跑MuJoCo；运行很快是正常的。
输出report.md、summary.json、cases.json（事后见证，不给在线算法）、protocol.json。
默认只在服务器由用户执行正式分析；本机仅代码测试。
