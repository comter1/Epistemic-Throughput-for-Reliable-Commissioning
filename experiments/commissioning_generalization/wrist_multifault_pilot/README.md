# 三关节多异常组合探索试验

本轮只交付代码，不替用户执行物理实验。采用现有三关节协议，成功目标不变：同一个关节在两次独立复检的完整四秒窗口 RMS 均大于1.25°，确认至少一个即可，不要求找全异常。

## 条件

- 关节5/6/7；正常噪声，不叠加上一轮噪声扫描。
- 25种复检动作、2秒静止+2.5秒探测+两次4.5秒复检，总13.5秒。
- 基础阻尼0.75–1.35，高阻尼3.25–5.5，各指定异常关节的数值独立抽取。
- 八组各32案例，总256：无高阻尼、仅5、仅6、5+6、仅7、5+7、6+7、5+6+7。
- 组间均衡是机制检查设计，不代表真实故障频率，也不同于原单异常试验分布。不能直接把总成功率与上一轮相减当作提升。
- 新评估种子7212000起，组别按index%8确定；算法只能看到探测观测，不能看到种子、组别、真实阻尼或未采集结果。
- 原最大斜率规则与归一化规则保持不变；归一化仍用之前预定的正常噪声单异常源案例，不根据本轮结果重拟合。

## 比较

整体结果中的fixed是全256案例共用一个预定轨迹对的事后最佳参考，允许两次轨迹相同或不同，支付相同探测和复检成本。
各组额外列出组内事后最佳fixed，这是知道组别后的更强参考，不能把八组最优选择拼起来当成一个不知道故障的固定算法。

same_profile_bank_reference：每案例事后挑一条轨迹重复两次的参考。
mixed_profile_bank_reference：允许每案例事后选择两条不同轨迹的参考。
两者都只用于检验提升空间，不能供选择器查询。
raw_missed_feasible / normalized_missed_feasible：存在成功的重复轨迹，但规则未选择成功的轨迹。逐案例种子同时记录以供复核。

所有物理失败/不安全案例保留在分母。正常状态不应取得性能异常确认，所以健康组的零成功不等于诊断错误。程序顺序执行，只需CPU；完整候选库的生成成本不同于单策略13.5秒路径成本。

## UCloud

将ZIP放到/work/Wrist后，解压到既有项目的experiments/commissioning_generalization中。包内包括wrist_multifault_pilot和动作依赖wrist_three_joint_pilot，不需要新的Python包。

```bash
export PYTHONPATH=.:src
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
/work/Wrist/venv/bin/python -m wrist_multifault_pilot.run \
 --asset-dir /work/Wrist/mujoco_menagerie/franka_emika_panda \
 --out /work/Wrist/runs/three-joint-multifault-01
```

输出目录必须未存在；如中断，保存日志后使用新目录重跑，当前不支持续跑。--cases必须为8的倍数；正式执行前固定，勿根据结果挑案例或改参数。

输出protocol.json、qualification.json、cases.jsonl和summary.json。protocol记录运行前源代码、版本、资产哈希与条件；资格检查失败即停止。资格检查通过仅支持基础动作可执行，多异常执行中的失败仍需完整报告。

本包只通过Python语法解析和八组分配逻辑检查，没有执行多异常物理试验，不声称任何预期优势。
