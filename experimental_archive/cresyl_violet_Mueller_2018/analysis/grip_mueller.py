"""GRIP benchmark: fixed ground-referenced variances; all off-diagonal
covariances can vary. Exact graph reduction + tangent RK4 sensitivities.
No noise covariance inferred: unit relative complex L2 per channel.
"""
from pathlib import Path
import json, argparse
import numpy as np
from scipy.optimize import lsq_linear, least_squares
from numba import njit, prange
from reproduce_mueller import (OUT, LABELS, N, W, hierarchy, rates, covariances,
                               envelope, fft, integrate, product, deriv)
CHANNELS={'2Q':(2,-1,-1),'1Q2Q':(1,1,-2)}
PAIRS=list(zip(*np.triu_indices(5,1)))
ACTIVE=[(1,2),(1,3),(2,4)] # e-e', e-f, e'-f'
AI=[PAIRS.index(p) for p in ACTIVE]
RAW=covariances()['total_unconstrained']
DIAG=RAW.diagonal().copy()
SCALE=np.sqrt(DIAG[:,None]*DIAG[None,:])
X0=np.array([RAW[i,j]/SCALE[i,j] for i,j in ACTIVE])
NAMES=[LABELS[i+1]+'–'+LABELS[j+1] for i,j in ACTIVE]

def nearest_frobenius(c):
    """Dykstra projection onto PSD cone intersect fixed diagonal affine space."""
    y=c.copy(); correction=np.zeros_like(c)
    for k in range(100000):
        a=y-correction
        ev,v=np.linalg.eigh(a)
        z=(v*np.maximum(ev,0))@v.T
        correction=z-a
        old=y; y=z.copy();np.fill_diagonal(y,c.diagonal())
        if np.linalg.norm(y-old)<1e-10 and np.linalg.eigvalsh(y).min()>-1e-9: break
    else: raise RuntimeError('Frobenius projection did not converge')
    return y

def completion(x):
    """Tree correlation PSD completion; isolated erel independent.
    Each edge of a tree may independently take any value in [-1,1].
    Off-tree correlation = product along path (Gaussian Markov tree).
    Not a claim of identification of the seven invisible entries.
    """
    a,b,c=x
    r=np.eye(5)
    for (i,j),v in {(1,2):a,(1,3):b,(2,4):c,(1,4):a*c,
                    (2,3):a*b,(3,4):b*a*c}.items(): r[i,j]=r[j,i]=v
    return r*SCALE

def coords(c): return np.array([c[i,j]/SCALE[i,j] for i,j in ACTIVE])

def graph(target):
    h=hierarchy(target,rates(RAW));d,a,b,k,c,start,ends=h
    f={start}; back={len(d)-1,*[int(i) for i in ends[W!=0]]}
    for reach,aa,bb in [(f,a,b),(back,b,a)]:
        while True:
            new=reach|{int(j) for i,j in zip(aa,bb) if i in reach}
            if new==reach: break
            reach.update(new)
    live=sorted(f&back)
    old_to_new={j:i for i,j in enumerate(live)}
    keep=np.array([(i in old_to_new and j in old_to_new) for i,j in zip(a,b)])
    aa=np.array([old_to_new[i] for i in a[keep]])
    bb=np.array([old_to_new[i] for i in b[keep]])
    # reconstruct labels from original hierarchy's deterministic enumeration
    orders=sorted(product(*(range(abs(x)+1) for x in target)),key=sum)
    states=[(o,i,j) for o in orders for i,j in product(range(6),repeat=2)
            if N[i]-N[j]==np.dot(o,np.sign(target))]
    dd=np.zeros((len(live),3))
    live_pairs=set()
    for new,old in enumerate(live):
        if old==len(d)-1: continue
        _,i,j=states[old]; pair=tuple(sorted((i-1,j-1)))
        if i!=j and min(i,j)>0:
            live_pairs.add(pair)
            if pair in ACTIVE:
                q=ACTIVE.index(pair); dd[new,q]=SCALE[pair]/1000.
    assert live_pairs==set(ACTIVE),live_pairs
    end=np.array([old_to_new.get(i,old_to_new[len(d)-1]) for i in ends])
    return d[live],aa,bb,k[keep],c[keep],old_to_new[start],end,dd

@njit
def jac_deriv(y,d,a,b,k,c,f,dd,result):
    # row 0 = forward; rows 1..3 are derivatives w.r.t. normalized correlation
    for q in range(4):
        for u in range(len(d)):
            result[q,u]=d[u]*y[q,u]
            if q>0: result[q,u]+=dd[u,q-1]*y[0,u]
        for u in range(len(a)):
            result[q,b[u]]+=c[u]*f[k[u]]*y[q,a[u]]

@njit(parallel=True)
def solve_tangent(delays,dt,pulse,pad,d,a,b,k,c,start,ends,dd,w):
    n=len(delays)
    out=np.empty((4,n,n),np.complex128)
    for z in prange(n*n):
        i,j=z//n,z%n
        t2=int(round(delays[i]/dt)); t3=int(round((delays[i]+delays[j])/dt))
        y=np.zeros((4,len(d)),np.complex128);y[0,start]=1
        k1=y.copy();k2=y.copy();k3=y.copy();k4=y.copy();tmp=y.copy()
        f=np.ones(4)
        for t in range(-pad,t3+pad):
            for stage in range(3):
                h=2*t+stage+2*pad
                for p,s in enumerate((0,t2,t3)):
                    idx=h-2*s
                    f[p+1]=pulse[idx] if 0<=idx<len(pulse) else 0.
                if stage==0:
                    jac_deriv(y,d,a,b,k,c,f,dd,k1);tmp[:]=y+dt/2*k1
                elif stage==1:
                    jac_deriv(tmp,d,a,b,k,c,f,dd,k2);tmp[:]=y+dt/2*k2
                    jac_deriv(tmp,d,a,b,k,c,f,dd,k3);tmp[:]=y+dt*k3
                else: jac_deriv(tmp,d,a,b,k,c,f,dd,k4)
            y+=dt/6*(k1+2*k2+2*k3+k4)
        for q in range(4):
            out[q,i,j]=y[q,-1]
            for p in range(6):out[q,i,j]+=w[p]*y[q,ends[p]]
    return out

class Model:
    def __init__(self,dt=.75,pad_fs=144):
        self.dt=dt;self.delays=np.arange(0,91,3.)
        self.pulse,self.pad=envelope(dt,pad=pad_fs,digitized=True)
        self.graphs={k:graph(v) for k,v in CHANNELS.items()}
        self.cache={};self.ref={};self.norm={};self.count=0
        for ch in CHANNELS:
            s,j=self.forward(X0,ch)
            self.ref[ch]=s;self.norm[ch]=np.linalg.norm(s)
        self.cache.clear()
    def forward(self,x,ch):
        key=(ch,np.asarray(x).tobytes())
        if key in self.cache:return self.cache[key]
        d,a,b,k,c,start,ends,dd=self.graphs[ch]
        d=d+dd@(x-X0)
        t=solve_tangent(self.delays,self.dt,self.pulse,self.pad,d,a,b,k,c,start,ends,dd,W)
        xax,yax,s=fft(t[0],ch);ix=(xax>=4)&(xax<=4.6);iy=(yax>=1.95)&(yax<=2.35)
        s=s[np.ix_(iy,ix)]
        j=np.stack([fft(t[k],ch)[2][np.ix_(iy,ix)] for k in range(1,4)],axis=-1)
        self.xax=xax[ix];self.yax=yax[iy]
        self.cache[key]=(s,j);self.count+=1
        # Bound memory (all optimizers ask for residual followed by Jacobian).
        if len(self.cache)>48:self.cache.pop(next(iter(self.cache)))
        return s,j
    def evaluate(self,x,chs):
        r=[];j=[]
        for ch in chs:
            a,b=self.forward(x,ch);a=(a-self.ref[ch]).ravel()/self.norm[ch]
            b=b.reshape(-1,3)/self.norm[ch]
            r.extend([a.real,a.imag]);j.extend([b.real,b.imag])
        return np.concatenate(r)/np.sqrt(len(chs)),np.concatenate(j)/np.sqrt(len(chs))
    def error(self,x,chs):return float(np.linalg.norm(self.evaluate(x,chs)[0]))

def main(dt=.75,tag=''):
    m=Model(dt)
    # Independently cross-check graph-pruned reference vs archived complete solver.
    saved=np.load(OUT/'mueller_spectra_digitized_long.npz')
    validation={}
    for ch in CHANNELS:
        sx=saved['energy_2Q_eV'];sy=saved['energy_1Q_eV']
        s=saved['total_unconstrained_'+ch+'_spectrum'][np.ix_((sy>=1.95)&(sy<=2.35),(sx>=4)&(sx<=4.6))]
        validation[ch+'_reference_relative_error']=float(np.linalg.norm(s-m.ref[ch])/np.linalg.norm(s))
        if dt==.75: assert validation[ch+'_reference_relative_error']<1e-10
        # derivative check: central difference of the unpruned archived integrator,
        # independently of tangent propagation, in each active coordinate.
        dc=[]
        for q in range(3):
            sp=[]
            for sign in [-1,1]:
                delta=sign*1e-4;C=RAW.copy();i,j=ACTIVE[q];C[i,j]+=delta*SCALE[i,j];C[j,i]=C[i,j]
                h=hierarchy(CHANNELS[ch],rates(C))
                t=integrate(m.delays,m.dt,m.pulse,m.pad,*h,W)
                x,y,S=fft(t,ch);sp.append(S[np.ix_((y>=1.95)&(y<=2.35),(x>=4)&(x<=4.6))])
            dc.append((sp[1]-sp[0])/2e-4)
        jac=m.forward(X0,ch)[1]
        validation[ch+'_jacobian_relative_error']=float(np.linalg.norm(np.stack(dc,axis=-1)-jac)/np.linalg.norm(jac))
        assert validation[ch+'_jacobian_relative_error']<1e-5
    print('Validation',validation,flush=True)
    frob=nearest_frobenius(RAW);xf=coords(frob)
    weighted=covariances()['total_psd'];xw=coords(weighted)
    report={'reference':'counterfactual total pure coherence rates; published literal model already PSD',
            'coordinates':NAMES,'reference_active_correlations':X0.tolist(),
            'fixed_diagonal':DIAG.tolist(), 'weighting':'per-channel complex L2 normalized by reference norm; joint RMS; no inferred noise',
            'validation':validation,'fits':{},'baseline':{},'dt':dt}
    dat={'raw_covariance':RAW,'frobenius_covariance':frob,'weighted_covariance':weighted,'xax':m.xax,'yax':m.yax,
         'reference_correlations':X0,'active_pairs':ACTIVE,'pair_indices':PAIRS}
    for name,xc,C in [('frobenius',xf,frob),('earlier_weighted',xw,weighted)]:
        report['baseline'][name]={'x':xc.tolist(),'covariance_eigenvalues':np.linalg.eigvalsh(C).tolist(),
                                  'errors':{ch:m.error(xc,[ch]) for ch in CHANNELS},
                                  'joint':m.error(xc,list(CHANNELS)),
                                  'covariance_frobenius_change':float(np.linalg.norm(C-RAW))}
    for chs in [['2Q'],['1Q2Q'],list(CHANNELS)]:
        key='joint' if len(chs)==2 else chs[0]
        print('Fit',key,flush=True)
        _,J=m.evaluate(X0,chs)
        G=J.T@J;evals,evecs=np.linalg.eigh(G)
        # Full 10D metric padded with exact graph null directions.
        full=np.zeros((10,10));full[np.ix_(AI,AI)]=G
        dat['G_'+key]=full;dat['G_active_'+key]=G
        lin=lsq_linear(J,J@X0,bounds=(-1,1),tol=1e-12,lsmr_tol=1e-12)
        xl=lin.x
        # exact nonlinear fit within box (which has an exact PSD completion).
        # Three deterministic starts, compare optimum costs; no global certificate.
        sols=[]
        for init in [xl,xf,np.zeros(3)]:
            sol=least_squares(lambda x:m.evaluate(x,chs)[0],np.clip(init,-1+1e-9,1-1e-9),
                              jac=lambda x:m.evaluate(x,chs)[1],bounds=(-1,1),ftol=1e-11,xtol=1e-11,gtol=1e-11,max_nfev=80)
            sols.append(sol)
        sol=min(sols,key=lambda sol:sol.cost);xn=sol.x
        record={'metric_eigenvalues_active':evals.tolist(),'metric_eigenvectors_columns':evecs.tolist(),
                'metric_rank_full':int(np.linalg.matrix_rank(full)), 'metric_condition_number_active':float(evals[-1]/evals[0]),
                'local_linear_predicted_error':float(np.linalg.norm(J@(xl-X0))),
                'nonlinear_multistart_objectives':[float(np.sqrt(2*s.cost)) for s in sols],
                'nonlinear_optimality':float(sol.optimality),'nonlinear_success':[bool(s.success) for s in sols],
                'methods':{}}
        for name,x in [('frobenius',xf),('local_grip',xl),('nonlinear_grip',xn)]:
            C=frob if name=='frobenius' else completion(x)
            assert np.linalg.eigvalsh(C).min()>-1e-7
            err={ch:m.error(x,[ch]) for ch in CHANNELS}
            record['methods'][name]={'x':x.tolist(),'errors':err,
                'joint':m.error(x,list(CHANNELS)), 'objective':m.error(x,chs),
                'covariance_eigenvalues':np.linalg.eigvalsh(C).tolist()}
            dat[key+'_'+name+'_covariance']=C
            for ch in CHANNELS:dat[key+'_'+name+'_'+ch]=m.forward(x,ch)[0]
        report['fits'][key]=record
        print(key,record,flush=True)
    for ch in CHANNELS:dat['reference_'+ch]=m.ref[ch]
    report['forward_tangent_solves']=m.count
    np.savez_compressed(OUT/('grip_mueller'+tag+'.npz'),**dat)
    (OUT/('grip_mueller'+tag+'.json')).write_text(json.dumps(report,indent=2)+'\n')
    print('Finished',m.count,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dt',type=float,default=.75);p.add_argument('--tag',default='')
    a=p.parse_args();main(a.dt,a.tag)
