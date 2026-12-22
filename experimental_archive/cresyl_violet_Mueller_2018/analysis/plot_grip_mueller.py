"""Original schematic and benchmark figures for GRIP."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from reproduce_mueller import OUT

plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'pdf.fonttype':42,'axes.labelsize':10})
def schematic():
    fig,ax=plt.subplots(figsize=(6.2,4.0),layout='constrained')
    x=np.linspace(.66,1.61,600);z=np.linspace(-.36,.59,600)
    X,Z=np.meshgrid(x,z);D=(X-1.25)**2+Z**2+1.8*(X-1.25)*Z
    ax.axvspan(x.min(),1,color='#159b79',alpha=.10)
    ax.axvspan(1,x.max(),color='#c44e52',alpha=.045)
    ax.axvline(1,color='#159b79',lw=2)
    cs=ax.contour(X,Z,D,levels=[.011875,.025,.0625,.11],colors=['#b77927']*4,linewidths=[1.6,1,1,1])
    ax.clabel(cs,fmt='%.3f',fontsize=8)
    ax.annotate('',xy=(1,0),xytext=(1.25,0),arrowprops=dict(arrowstyle='-|>',color='#64748b',lw=2))
    ax.annotate('',xy=(1,.225),xytext=(1.25,0),arrowprops=dict(arrowstyle='-|>',color='#159b79',lw=2))
    ax.plot(1.25,0,'o',color='#b84649',ms=7)
    ax.plot(1,0,'o',color='#64748b',ms=7)
    ax.plot(1,.225,'o',color='#159b79',ms=8)
    ax.annotate('Reference\n(1.25, 0)',(1.25,0),xytext=(1.39,.06),ha='left',color='#a73540',arrowprops=dict(arrowstyle='-',color='#a73540'))
    ax.annotate('Frobenius\n(1, 0)',(1,0),xytext=(.94,-.12),ha='right',color='#485766')
    ax.annotate('GRIP\n(1, 0.225)',(1,.225),xytext=(.94,.28),ha='right',color='#147b63')
    ax.text(.69,.53,'Admissible',color='#147b63',weight='bold')
    ax.text(1.31,.53,'Inadmissible',color='#a73540',weight='bold')
    ax.set(xlim=(.66,1.61),ylim=(-.36,.59),xlabel=r'Correlation $x$',ylabel=r'Correlation $z$')
    ax.set_aspect('equal')
    fig.savefig(OUT/'grip_projection_schematic.pdf',bbox_inches='tight')
    fig.savefig(OUT/'grip_projection_schematic.png',dpi=180,bbox_inches='tight')
    plt.close(fig)

def benchmark():
    data=np.load(OUT/'grip_mueller.npz')
    report=json.loads((OUT/'grip_mueller.json').read_text())
    keys=['2Q','1Q2Q','joint'];labels=['2Q','1Q–2Q','Joint']
    methods=['frobenius','local_grip','nonlinear_grip'];names=['Frobenius','Local GRIP','Nonlinear GRIP'];colors=['#64748b','#d29b45','#159b79']
    fig,axs=plt.subplots(2,2,figsize=(8.0,6.6),layout='constrained');axs=axs.ravel()
    ax=axs[0]
    for i,k in enumerate(keys):
        g=np.array(report['fits'][k]['metric_eigenvalues_active'])
        ax.semilogy(np.arange(1,4),g[::-1],'o-',label=labels[i])
    ax.set(xticks=[1,2,3],xlabel='Active metric eigenmode',ylabel='Eigenvalue')
    ax.legend(frameon=False);ax.set_title('(a) Response metric')
    ax.text(.03,.03,'7 exact null coordinates',transform=ax.transAxes,fontsize=9)
    ax=axs[1];xx=np.arange(3)
    for i,method in enumerate(methods):
        yy=[100*report['fits'][k]['methods'][method]['objective'] for k in keys]
        ax.bar(xx+(i-1)*.23,yy,.22,color=colors[i],label=names[i])
    ax.set(xticks=xx,xticklabels=labels,ylabel='Relative spectral discrepancy (%)');ax.set_title('(b) Projection objective')
    ax.legend(frameon=False,fontsize=8)
    ax=axs[2]
    # Cross-channel performance of nonlinear projections, including joint compromise
    for i,k in enumerate(keys):
        rr=report['fits'][k]['methods']['nonlinear_grip']['errors']
        ax.bar(np.arange(2)+(i-1)*.23,[100*rr[ch] for ch in keys[:2]],.22,label=labels[i])
    ax.set(xticks=[0,1],xticklabels=labels[:2],ylabel='Relative spectral discrepancy (%)');ax.legend(title='Fitted to',frameon=False,fontsize=8);ax.set_title('(c) Cross-channel transfer')
    ax=axs[3]
    for i,k in enumerate(keys):
        rr=report['fits'][k]['methods']['nonlinear_grip']['x']
        ax.bar(np.arange(3)+(i-1)*.23,rr,.22,label=labels[i])
    for level in [-1,1]:ax.axhline(level,color='0.5',ls=':',lw=1)
    ax.scatter(np.arange(3),report['reference_active_correlations'],marker='x',s=35,color='black',label='Reference',zorder=5)
    ax.set(xticks=[0,1,2],xticklabels=["e–e′","e–f","e′–f′"],ylim=(-1.2,1.6),ylabel='Normalized correlation');ax.legend(frameon=False,fontsize=8,ncol=2);ax.set_title('(d) Selected correlations')
    fig.savefig(OUT/'grip_mueller_comparison.pdf',bbox_inches='tight');fig.savefig(OUT/'grip_mueller_comparison.png',dpi=180,bbox_inches='tight')
    plt.close(fig)

if __name__=='__main__':
    schematic()
    if (OUT/'grip_mueller.json').exists():benchmark()
