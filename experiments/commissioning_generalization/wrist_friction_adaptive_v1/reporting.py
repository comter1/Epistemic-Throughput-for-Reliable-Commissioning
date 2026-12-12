"""Paired exact-set primary score; calibrated decisions are reported separately."""
import numpy as np
from scipy.stats import binomtest
from wrist_phase1_v1.model import BITS


def correct(r):return r.get('forced_mask')==r['truth'] and r['status']!='failed'

def summarize(pairs):
    n=len(pairs);summaries=[]
    for method in ('plan_once','adaptive'):
        rows=[p[method] for p in pairs]
        confident=[r for r in rows if r.get('resolved') and r['status']!='failed']
        cc=sum(r['states']==BITS[r['truth']].tolist() for r in confident)
        summaries.append(dict(method=method,n=n,correct=sum(correct(r) for r in rows),
            accuracy=sum(correct(r) for r in rows)/n,confidence_correct=cc,confidence_outputs=len(confident),
            confidence_coverage=len(confident)/n,confidence_wrong=len(confident)-cc,
            confidence_conditional_accuracy=cc/len(confident) if confident else None,
            failures=sum(r['status']=='failed' for r in rows),
            mean_acquisition_s=float(np.mean([r['acquisition_s'] for r in rows])),
            mean_planning_s=float(np.mean([r['planning_s'] for r in rows])),
            mean_diagnosis_s=float(np.mean([r['diagnosis_s'] for r in rows])),
            mean_total_s=float(np.mean([r['acquisition_s']+r['planning_s']+r['diagnosis_s'] for r in rows])),
            by_fault_mask={str(k):dict(n=sum(r['truth']==k for r in rows),correct=sum(correct(r) and r['truth']==k for r in rows)) for k in range(8)}))
    diff=np.array([int(correct(p['adaptive']))-int(correct(p['plan_once'])) for p in pairs])
    wins=int((diff==1).sum());losses=int((diff==-1).sum());rng=np.random.default_rng(90741)
    boot=diff[rng.integers(0,n,size=(5000,n))].mean(axis=1)
    changed=[p for p in pairs if p['adaptive'].get('changed_second',False)]
    return dict(summaries=summaries,paired=dict(delta_accuracy=float(diff.mean()),wins=wins,losses=losses,
        bootstrap_95=np.quantile(boot,[.025,.975]).tolist(),mcnemar_exact_two_sided_p=float(binomtest(wins,wins+losses,.5).pvalue) if wins+losses else 1.,
        changed_second=len(changed),changed_second_wins=sum(correct(p['adaptive']) and not correct(p['plan_once']) for p in changed),
        changed_second_losses=sum(correct(p['plan_once']) and not correct(p['adaptive']) for p in changed)),
        probe_only=dict(n=n,correct=sum(p.get('probe_forced_mask')==p['truth'] for p in pairs)),
        note='Fresh same-distribution paired cases. Approximate source-model planning; no guarantee of optimality or universal Adaptive superiority. Confidence calibration is empirical, not a reliability guarantee.')


def write_report(root,summary,smoke):
    s=summary;p=s['paired'];n=s['summaries'][0]['n']
    lines=['# 两次复测：Plan-Once 与逐步 Adaptive','',
        '技术冒烟，不作为研究结论。' if smoke else '新的独立测试案例；模型和协议在测试前冻结。',
        '摩擦U(0,1.0) N·m，原阻尼/轨迹/噪声不变；4.5秒初始检查＋两次4.5秒复测＝13.5秒。',
        '两者共用初始计划及第一条复测；只有Adaptive收到第一条结果后改选第二条。',
        '主指标为强制输出最可能故障集合的完整正确率，失败计错；置信度输出独立列出。','',
        '|方法|完整正确数|完整正确率|置信度输出数|置信度正确数|置信度错误数|失败|平均采集秒|平均规划秒|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in s['summaries']:
        lines.append(f"|{r['method']}|{r['correct']}/{n}|{r['accuracy']:.2%}|{r['confidence_outputs']}|{r['confidence_correct']}|{r['confidence_wrong']}|{r['failures']}|{r['mean_acquisition_s']:.2f}|{r['mean_planning_s']:.4f}|")
    lines+=['',f"同批案例仅粗测正确：{s['probe_only']['correct']}/{n}。",
        f"Adaptive独有正确：{p['wins']}例；Plan-Once独有正确：{p['losses']}例。",
        f"正确率差：{p['delta_accuracy']*100:.2f}个百分点；按案例配对bootstrap 95%区间：[{p['bootstrap_95'][0]*100:.2f}, {p['bootstrap_95'][1]*100:.2f}]。",
        f"配对McNemar精确双侧p值：{p['mcnemar_exact_two_sided_p']:.6g}。",
        f"Adaptive改选第二条：{p['changed_second']}/{n}例；其中新增正确{p['changed_second_wins']}例、丢失正确{p['changed_second_losses']}例。",
        '','有限概率模型及Monte Carlo规划可能不准确；本实验只检验该冻结方法在此分布上的表现。',
        '不根据本测试结果重新训练、改阈值或选参数。未发现差异不等于证明两者等价；观察到优势也不等于普遍最优。',
        '采集秒是协议规定的试验时间；独立复位工程耗时未计入。规划/诊断CPU时间单独报告。']
    (root/'report.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(6,4));y=np.array([r['accuracy'] for r in s['summaries']]);z=1.96
    center=(y+z*z/(2*n))/(1+z*z/n);half=z*np.sqrt(y*(1-y)/n+z*z/(4*n*n))/(1+z*z/n)
    ax.bar([0,1],y,color=['#6285b5','#dc8540'],alpha=.85)
    ax.errorbar([0,1],center,yerr=half,fmt='none',ecolor='black',capsize=4)
    ax.set(xticks=[0,1],xticklabels=['Plan-Once','Adaptive'],ylabel='Exact fault-set accuracy',ylim=(0,1.06))
    ax.set_title('Two rechecks, 13.5 s acquisition budget')
    fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(root/('adaptive_comparison.'+ext),dpi=200)
    plt.close(fig)
