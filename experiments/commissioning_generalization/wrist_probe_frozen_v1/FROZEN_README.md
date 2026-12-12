# 冻结单次探测基准

阈值只由 128 个训练案例拟合，模型文件 audit/model.json 与 frozen_protocol.json 已冻结。
新测试种子 4112000–4112319，共 320 个案例，与既有训练、验证、冒烟测试不同。
每案例原静止检查 2 秒 + 原 LOW_PROBE 2.5 秒，使用两个连续斜率直接分类四种阻尼状态。
未进行任何测试后调参，不使用原粗分箱。此基准不提供校准后的逐例置信度，不能与“后验达到 0.95 才停止”混为同一协议。

本机已有 MuJoCo 环境完成测试：320/320 正确，0 错误、0 物理失败/不安全案例；正常32、仅5异常133、仅7异常141、双异常14。总体正确率 Wilson 95% 区间 [0.98814, 1]。双异常样本仍少，不能推出所有分布下必然正确。每案例4.5模拟秒；320案例实际执行约7.56墙钟秒，硬件耗时不等于模拟时间。

在 UCloud 解压本包后，从所在目录执行（输出目录必须未存在）：

```bash
/work/Wrist/venv/bin/python wrist_probe_frozen_v1/frozen_test.py \
  --project /work/Wrist/code/Epistemic-Throughput-for-Reliable-Commissioning-codex-wrist-module-recheck-v1/experiments/commissioning_generalization \
  --asset-dir /work/Wrist/mujoco_menagerie/franka_emika_panda \
  --out /work/Wrist/runs/probe-frozen-01
```

脚本检查源码、模型、资产哈希；在首个案例执行前写 sealed_run.json，完整记录每个案例和原始轨迹；失败保留在分母。版本变化会记录。复跑同种子用于复现，不算第二组独立证据。
