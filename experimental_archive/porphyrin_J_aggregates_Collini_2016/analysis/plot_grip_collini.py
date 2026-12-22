"""Collini/Mueller geometry and spectral projection comparison."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from grip_collini import OUT
mu=Path(__file__).resolve().parents[2]/'cresyl_violet_Mueller_2018/data/processed/grip_mueller.json'
def main():
    r=json.loads((OUT/'grip_collini.json').read_text());m=json.loads(mu.read_text())
    keys=['R','NR','DQC','joint'];labels=['R','NR','DQC','Joint']
    colors=['#3975b7','#d97724','#8c62aa','#159b79']
    methods=['frobenius','local_grip','nonlinear_grip']; names=['Frobenius','Local GRIP','Nonlinear GRIP']; mc=['#68788b','#d29b45','#159b79']
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,axs=plt.subplots(2,2,figsize=(8.2,6.8),layout='constrained')
    ax=axs[0,0]
    for k,label,color in zip(keys,labels,colors):
        ev=np.array(r['fits'][k]['eigenvalues'])[::-1]
        ax.semilogy([1,2,3],ev,'o-',label=label,color=color)
    ax.semilogy([1,2,3],np.array(m['fits']['joint']['metric_eigenvalues_active'])[::-1],'D--',color='black',label='Mueller joint')
    ax.set(xticks=[1,2,3],xlabel='Active eigenmode (largest first)',ylabel='Metric eigenvalue',title='(a) Response geometry')
    ax.legend(frameon=False,fontsize=8,ncol=2)
    ax=axs[0,1]
    for i,(p,label,color) in enumerate(zip(methods,names,mc)):
        vals=[100*r['fits'][k]['methods'][p]['objective'] for k in keys]
        ax.bar(np.arange(4)+(i-1)*.23,vals,.22,label=label,color=color)
    ax.set(xticks=np.arange(4),xticklabels=labels,ylabel='Relative discrepancy (%)',title='(b) Collini projection objectives')
    ax.set_ylim(0,14);ax.legend(frameon=False,fontsize=8,loc='upper right')
    ax=axs[1,0]
    ref=np.array(r['settings']['reference_correlations'])
    for i,(k,label,color) in enumerate(zip(keys,labels,colors)):
        ax.bar(np.arange(3)+(i-1.5)*.18,r['fits'][k]['methods']['nonlinear_grip']['x'],.17,label=label,color=color)
    ax.scatter(np.arange(3),ref,marker='x',c='black',zorder=4,label='Reference')
    ax.set(xticks=np.arange(3),xticklabels=['1–3','1–f','3–f'],ylabel='Selected correlation',title='(c) Collini repaired covariance')
    ax.legend(frameon=False,fontsize=8,ncol=2)
    ax=axs[1,1]
    for i,(k,label,color) in enumerate(zip(keys,labels,colors)):
        rec=r['fits'][k]['methods']['nonlinear_grip']['errors']
        ax.bar(np.arange(3)+(i-1.5)*.18,[100*rec[ch] for ch in keys[:3]],.17,color=color,label=label)
    ax.set(xticks=np.arange(3),xticklabels=labels[:3],ylabel='Relative discrepancy (%)',title='(d) Cross-channel predictions')
    ax.set_ylim(0,.61);ax.legend(title='Optimized to',frameon=False,fontsize=8,ncol=2,loc='upper right')
    fig.savefig(OUT/'grip_collini_comparison.pdf',bbox_inches='tight')
    fig.savefig(OUT/'grip_collini_comparison.png',dpi=180,bbox_inches='tight')
    plt.close(fig)
if __name__=='__main__':main()
