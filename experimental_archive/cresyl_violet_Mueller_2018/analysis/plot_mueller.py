"""Plot real spectra with common normalization for the PSD comparison."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent.parent/'data/processed'
import argparse
p=argparse.ArgumentParser();p.add_argument('--tag',default='');args=p.parse_args()
d=np.load(ROOT/('mueller_spectra'+args.tag+'.npz'))
x=d['energy_2Q_eV']; y=d['energy_1Q_eV']
ix=(x>=4)&(x<=4.6);iy=(y>=1.95)&(y<=2.35)
x=x[ix];y=y[iy]
names=['literal','total_unconstrained','total_psd']
titles=['Published jump weights','Total rates (non-PSD)','Total rates (PSD)','PSD − non-PSD']
fig,axs=plt.subplots(2,4,figsize=(13.2,6.1),layout='constrained',sharex=True,sharey=True)
for row,ch in enumerate(['2Q','1Q2Q']):
    ss=[d[n+'_'+ch+'_spectrum'][np.ix_(iy,ix)] for n in names]
    ref=abs(ss[1]).max()
    zz=[ss[0].real/abs(ss[0]).max(),ss[1].real/ref,ss[2].real/ref,(ss[2]-ss[1]).real/ref]
    for col,z in enumerate(zz):
        ax=axs[row,col]
        lim=1 if col<3 else .1
        im=ax.pcolormesh(x,y,z,cmap='RdBu_r',shading='auto',vmin=-lim,vmax=lim)
        ax.plot(x,x/2,'k:',lw=.8,alpha=.6)
        ax.set_ylim(y.min(),y.max())
        if row==0: ax.set_title(titles[col],fontsize=10)
        if row==1: ax.set_xlabel('2Q energy (eV)')
        if col==0: ax.set_ylabel(('2Q' if row==0 else '1Q–2Q')+' · 1Q energy (eV)')
        if col==2 or col==3: fig.colorbar(im,ax=ax,shrink=.8, label='Re S / peak |S|')
fig.suptitle('Mueller cresyl violet: finite-pulse fourth-order action spectra\nPublished model self-normalized; counterfactual models share a scale',fontsize=13)
fig.savefig(ROOT/('mueller_psd_comparison'+args.tag+'.png'),dpi=180)
# Abs spectra and projections, independently normalized to test qualitative match.
fig,axs=plt.subplots(2,4,figsize=(13.2,6),layout='constrained')
for row,ch in enumerate(['2Q','1Q2Q']):
    for col,n in enumerate(names):
        s=abs(d[n+'_'+ch+'_spectrum'][np.ix_(iy,ix)])
        ax=axs[row,col]; ax.pcolormesh(x,y,s/s.max(),cmap='inferno',shading='auto',vmin=0,vmax=1)
        ax.set_title(titles[col] if row==0 else '')
        ax.set_xlabel('2Q energy (eV)');ax.set_ylabel('1Q energy (eV)')
        proj=np.trapezoid(s,x,axis=1)
        axs[row,3].plot(y,proj/proj.max(),label=titles[col])
    axs[row,3].set_xlabel('1Q energy (eV)');axs[row,3].set_ylabel('Normalized 1Q projection')
    axs[row,3].legend(fontsize=7)
fig.suptitle('Magnitude spectra and 1Q projections: '+ '2Q (top), 1Q–2Q (bottom)')
fig.savefig(ROOT/('mueller_magnitude_comparison'+args.tag+'.png'),dpi=180)
