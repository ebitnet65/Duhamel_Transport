"""Figure: weak coordinate profile and time-domain sensitivity."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from grip_mueller import OUT
def main():
    r=json.loads((OUT/'grip_mueller_geometry.json').read_text())
    d=np.load(OUT/'grip_mueller_timing.npz')
    keys=['2Q','1Q2Q','joint']; labels=['2Q','1Q–2Q','Joint']; colors=['#3975b7','#d97724','#159b79']
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,axs=plt.subplots(2,2,figsize=(8,6.4),layout='constrained')
    for ch,label,col in zip(keys,labels,colors):
        a=r['profile'][ch];q=np.array([v['q'] for v in a]);e=100*np.array([v['error'] for v in a])
        j=e.argmin()
        axs[0,0].plot(q,e,color=col,label=label);axs[0,0].scatter(q[j],e[j],color=col,s=24,zorder=4)
        axs[0,1].plot(q,e-e[j],color=col,label=label);axs[0,1].scatter(q[j],0,color=col,s=24,zorder=4)
    for j in range(2):
        axs[0,j].set(xlabel=r'Fixed $r_{ee\prime}$',xlim=(-1,1),xticks=[-1,-.5,0,.5,1])
        axs[0,j].grid(alpha=.16)
    axs[0,0].set(title='(a) Nonlinear response profile',ylabel='Spectral discrepancy (%)')
    axs[0,0].legend(loc='lower right',bbox_to_anchor=(.98,.14),frameon=False)
    axs[0,1].set(title='(b) Excess above optimum',ylabel='Excess (percentage points)')
    delay=d['delay_fs'];scale=abs(d['2Q_time'][1]).max()
    for j,(ch,label) in enumerate(zip(keys[:2],labels[:2])):
        ax=axs[1,j]
        v=abs(d[ch+'_time'][1])/scale
        im=ax.pcolormesh(delay,delay,np.log10(np.maximum(v.T,1e-4)),cmap='magma',vmin=-4,vmax=0,shading='nearest')
        ax.axvline(15,color='white',ls='--',lw=.8,alpha=.8)
        ax.axhline(15,color='white',ls='--',lw=.8,alpha=.8)
        ax.set(xlabel=r'First delay $\tau$ (fs)',ylabel=r'Second delay $t$ (fs)',title=f'({chr(99+j)}) {label}: weak-coordinate sensitivity',aspect='equal')
    cb=fig.colorbar(im,ax=axs[1,:],shrink=.9,pad=.02,label=r'$\log_{10}(|\partial s/\partial r_{ee\prime}|/\max|\partial s/\partial r_{ee\prime}|)$')
    fig.savefig(OUT/'grip_mueller_geometry.pdf',bbox_inches='tight')
    fig.savefig(OUT/'grip_mueller_geometry.png',dpi=180,bbox_inches='tight')
if __name__=='__main__':main()
