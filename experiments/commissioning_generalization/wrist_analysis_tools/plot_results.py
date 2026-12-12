#!/usr/bin/env python3
"""Plot measured wrist results; no simulation, fitting, or invented error bars.
Requires matplotlib and numpy. English figure labels avoid server CJK-font issues.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def load(p):
    with p.open(encoding='utf-8') as f:return json.load(f)


def validate_count(v,n):
    if n<=0 or not 0<=v<=n:raise ValueError(f'Invalid count {v}/{n}')
    return 100*v/n


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('holdout','replication','noise','multifault','out'):
        p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--dpi',type=int,default=300)
    a=p.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import PercentFormatter
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,
        'axes.titlesize':14,'axes.titleweight':'bold','axes.labelsize':11,
        'axes.spines.top':False,'axes.spines.right':False,
        'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'})
    if a.out.exists() and any(a.out.iterdir()):raise ValueError('Use a new/empty output folder')
    a.out.mkdir(parents=True,exist_ok=True)
    h,r=load(a.holdout),load(a.replication)
    noise=sorted(load(a.noise)['summaries'],key=lambda x:x['noise_scale'])
    multi=load(a.multifault)['summaries']
    allmulti=next(x for x in multi if x['group']=='balanced_all')
    groups={int(x['group']):x for x in multi if x['group']!='balanced_all'}
    if set(groups)!=set(range(8)):raise ValueError('Expected all eight fault groups')
    if sum(x['n'] for x in groups.values())!=allmulti['n']:raise ValueError('Group totals mismatch')
    for x in noise:
        if x['policy_cap_s']!=13.5:raise ValueError('Unexpected noise budget')
    for x in multi:
        if x['policy_cap_s']!=13.5:raise ValueError('Unexpected multi-fault budget')
    BLUE='#2463A6';ORANGE='#D9822B';GREEN='#21866B';GRAY='#64748B'
    records=[]
    def record(condition,method,count,n):
        pct=validate_count(count,n)
        records.append([condition,method,count,n,pct])
        return pct
    def style(ax):
        ax.set_ylim(0,108);ax.set_yticks(range(0,101,20));ax.yaxis.set_major_formatter(PercentFormatter(100))
        ax.set_ylabel('Confirmed cases / all cases');ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
    def label(ax,bars,counts,ns):
        for b,c,n in zip(bars,counts,ns):
            ax.text(b.get_x()+b.get_width()/2,b.get_height()+1.5,f'{c}/{n}\n{100*c/n:.1f}%',ha='center',va='bottom',fontsize=9)
    def original(ax,log=False):
        data=[h,r];x=np.arange(2);ns=[d['cases'] for d in data]
        ac=[d['adaptive_successes'] for d in data];fc=[d['best_fixed_successes'] for d in data]
        if log:
            for i,d in enumerate(data):
                record('original_'+d['split'],'adaptive',ac[i],ns[i]);record('original_'+d['split'],'best_fixed',fc[i],ns[i])
        b=ax.bar(x-.19,[validate_count(c,n) for c,n in zip(fc,ns)],.35,color=ORANGE,label='Best fixed profile')
        label(ax,b,fc,ns)
        b=ax.bar(x+.19,[validate_count(c,n) for c,n in zip(ac,ns)],.35,color=BLUE,label='Probe-guided rule')
        label(ax,b,ac,ns)
        ax.set_xticks(x,['Holdout','Replication']);style(ax)
        ax.set_title('Original two-joint experiment')
        ax.legend(loc='upper left',bbox_to_anchor=(0,1.20),ncol=2,frameon=False,fontsize=9)
    def noise_plot(ax,log=False):
        x=np.arange(len(noise));ns=[d['n'] for d in noise]
        raw=[d['raw_success'] for d in noise];norm=[d['normalized_success'] for d in noise]
        series=[('best_fixed_pair_success','Best fixed pair',ORANGE,'s'),
                ('raw_success','Both adaptive rules' if raw==norm else 'Raw adaptive rule',BLUE,'o')]
        if raw!=norm:series.append(('normalized_success','Normalized adaptive rule',GREEN,'^'))
        for key,name,color,marker in series:
            vals=[validate_count(d[key],d['n']) for d in noise]
            ax.plot(x,vals,marker=marker,lw=2.2,color=color,label=name,markersize=7)
        # Record both rules even if identical and rendered as one line.
        if log:
            for d in noise:
                for key in ('raw_success','normalized_success','best_fixed_pair_success','feasible_bank_reference'):
                    record(f'noise_{d["noise_scale"]}x',key,d[key],d['n'])
        for i,d in enumerate(noise):
            ax.annotate(f'{d["raw_success"]}/{d["n"]}',(i,100*d['raw_success']/d['n']),xytext=(0,9),textcoords='offset points',ha='center',fontsize=9)
            ax.annotate(f'{d["best_fixed_pair_success"]}/{d["n"]}',(i,100*d['best_fixed_pair_success']/d['n']),xytext=(0,-16),textcoords='offset points',ha='center',fontsize=9)
        ax.set_xticks(x,[f'{d["noise_scale"]:g}x' for d in noise]);ax.set_xlabel('Probe encoder noise standard deviation multiplier')
        style(ax);ax.set_title('Three joints: probe-noise sensitivity')
        ax.legend(loc='upper left',bbox_to_anchor=(0,1.20),ncol=2,frameon=False,fontsize=9)
    def multi_plot(ax,log=False):
        order=[0,1,2,4,3,5,6,7]
        labels=['Healthy','J5','J6','J7','J5+J6','J5+J7','J6+J7','J5+J6+J7']
        data=[groups[k] for k in order];x=np.arange(8)
        raw=[d['raw_success'] for d in data];norm=[d['normalized_success'] for d in data]
        vals=[validate_count(d['raw_success'],d['n']) for d in data]
        ax.bar(x,vals,.58,color=BLUE,label='Both adaptive rules' if raw==norm else 'Raw adaptive rule')
        if raw!=norm:ax.scatter(x,[validate_count(d['normalized_success'],d['n']) for d in data],marker='^',s=55,color=GREEN,label='Normalized rule',zorder=4)
        reference=[validate_count(d['same_profile_bank_reference'],d['n']) for d in data]
        ax.scatter(x,reference,s=95,facecolors='none',edgecolors=GRAY,linewidths=1.5,label='Candidate-bank reference',zorder=5)
        for i,d in enumerate(data):
            ax.text(i,vals[i]+2,f'{d["raw_success"]}/{d["n"]}',ha='center',fontsize=9)
        ax.set_xticks(x,labels,rotation=25,ha='right');style(ax)
        ax.set_xlabel('Joints assigned high damping');ax.set_title('Three joints: simultaneous high damping')
        ax.legend(loc='upper left',bbox_to_anchor=(0,1.19),ncol=2,frameon=False,fontsize=9)
        if log:
            for d in multi:
                for key in ('raw_success','normalized_success','best_fixed_pair_success','same_profile_bank_reference'):
                    record('multifault_'+d['group'],key,d[key],d['n'])
    footer='13.5 s cap. Confirmation: the same joint exceeds 1.25° full-window RMS on two independent rechecks.\nCounts include healthy cases and failures. Candidate-bank references are retrospective, not theoretical optima.'
    def save(fig,name):
        fig.savefig(a.out/(name+'.png'),dpi=a.dpi,bbox_inches='tight')
        fig.savefig(a.out/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
    for name,fn,width,note in [
        ('01_original_reproduction',original,9,'Fixed profile is the best on each evaluation split; it is a strong retrospective comparator.'),
        ('02_probe_noise',noise_plot,10,'Noise conditions share cases and verification trials; they are paired, not independent samples.'),
        ('03_multiple_faults',multi_plot,12,'Eight balanced groups; healthy zero confirmation is expected. Group-specific fixed optima are intentionally not plotted.')]:
        fig,ax=plt.subplots(figsize=(width,6.2));fn(ax,True)
        fig.subplots_adjust(top=.78,bottom=.25,left=.1,right=.97)
        fig.text(.05,.04,footer+'\n'+note,fontsize=9,color='#475569',va='bottom')
        save(fig,name)
    fig=plt.figure(figsize=(16,10.5));gs=fig.add_gridspec(2,2,hspace=.78,wspace=.25)
    original(fig.add_subplot(gs[0,0]));noise_plot(fig.add_subplot(gs[0,1]));multi_plot(fig.add_subplot(gs[1,:]))
    fig.suptitle('Adaptive rechecks: reproduction and robustness checks',fontsize=20,fontweight='bold',y=.99)
    fig.subplots_adjust(top=.85,bottom=.20,left=.07,right=.97)
    fig.text(.05,.03,footer+'\nDifferent panels use different case distributions/action libraries; do not interpret them as a single improvement curve.',fontsize=10,color='#475569')
    save(fig,'00_overview')
    with (a.out/'plotted_data.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['condition','method','successes','cases','percent']);w.writerows(records)
    manifest={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in (a.holdout,a.replication,a.noise,a.multifault,Path(__file__))}
    (a.out/'source_hashes.json').write_text(json.dumps(manifest,indent=2))
    (a.out/'report_notes.txt').write_text(
        '汇报口径：成功率是取得至少一个关节重复超标证据的比例，不是完整故障分类准确率。\n'
        '图1：原两关节实验复现；图2：三关节探测噪声敏感性；图3：三关节同时多异常。\n'
        '图2相同自适应曲线合并展示，CSV仍记录两种方法。图3空心圈为事后结果库参考，与柱顶重合表示规则没有错过可成功案例。\n'
        '正常案例不能确认异常，所以零确认不是判断失败。不同面板不直接比较总体提升。\n'
        '没有绘制统计误差棒；柱状图和折线均为当前样本的描述统计，不代表显著性或理论最优。\n'
        f'多异常整体：原规则 {allmulti["raw_success"]}/{allmulti["n"]}，归一化规则 {allmulti["normalized_success"]}/{allmulti["n"]}，'
        f'全体共用最佳固定轨迹对 {allmulti["best_fixed_pair_success"]}/{allmulti["n"]}。\n',encoding='utf-8')
    print('Saved four figures (PNG + PDF), plotted_data.csv, source_hashes.json and report_notes.txt to',a.out)

if __name__=='__main__':main()
