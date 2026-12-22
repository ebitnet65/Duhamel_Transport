"""Collini et al. (2016), SI S2/S3: four electronic states, two vibronic modes.
Finite-pulse phase-selected cubic response via a perturbative subset hierarchy.
No experimental arrays are used. Pulse and dipoles reconstructed from Fig. 1/S1.
"""
from pathlib import Path
import argparse, json
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import expm_multiply
from scipy.optimize import brentq
from scipy.integrate import trapezoid
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = 2*np.pi*2.99792458e-5   # radians/fs per cm^-1
K0 = np.array([[52.,62.2,40.],[62.2,80.,0.],[40.,0.,80.]]) # ps^-1
Q = np.array([0,1,1,2])
ENERGIES = np.array([0.,20400.,20780.,40970.])
MODES = np.array([258.,334.])
G = MODES*np.array([.24,.2])
CARRIER = 20420.
SECTORS = {"R":(-1,1,1), "NR":(1,-1,1), "DQC":(1,1,-1)}

def psd_repair(k):
    # Hold diagonal and all of SQ block fixed. Euclidean projection of f
    # cross-covariances to Schur-complement ellipse, with tiny interior margin.
    A=k[:2,:2]; b=k[:2,2]; cap=k[2,2]-1e-6
    vals,U=np.linalg.eigh(A); z=U.T@b
    if np.sum(z*z/vals)<=cap: return k.copy()
    lam=brentq(lambda l:np.sum((z/(1+l/vals))**2/vals)-cap,0,1e5)
    v=U@(z/(1+lam/vals))
    out=k.copy();out[:2,2]=out[2,:2]=v
    return out

def rates(k):
    K=np.pad(k,((1,0),(1,0)))
    return (K.diagonal()[:,None]+K.diagonal()[None,:])/2-K

def dipole(N):
    # Open chain, hard-core eigenfunctions, projected onto 0,1,3,(1,2).
    m=np.arange(1,N+1)
    phi=lambda j:np.sqrt(2/(N+1))*np.sin(np.pi*j*m/(N+1))
    p1,p2,p3=phi(1),phi(2),phi(3)
    ii,jj=np.triu_indices(N,1)
    wf=p1[ii]*p2[jj]-p2[ii]*p1[jj]
    out=np.zeros((4,4))
    out[1,0]=p1.sum();out[2,0]=p3.sum()
    out[3,1]=wf@(p1[ii]+p1[jj]);out[3,2]=wf@(p3[ii]+p3[jj])
    return out/out[1,0]

class Model:
    def __init__(self,K,n,N=13,temp=295.,carrier=CARRIER):
        self.K=K;self.n=n;self.carrier=carrier
        I=sp.eye(n,format="csr"); a=sp.diags(np.sqrt(np.arange(1,n)),1,shape=(n,n),format="csr")
        aa=sp.kron(a,I,format="csr"); ab=sp.kron(I,a,format="csr")
        iv=sp.eye(n*n,format="csr"); self.nv=n*n; self.d=4*self.nv
        Hv=MODES[0]*(aa.T@aa)+MODES[1]*(ab.T@ab)
        V=G[0]*(aa+aa.T)+G[1]*(ab+ab.T)
        ex=np.zeros((4,4));ex[1,2]=ex[2,1]=1
        H=C*(sp.kron(sp.diags(ENERGIES-Q*carrier),iv)+sp.kron(sp.eye(4),Hv)+sp.kron(ex,V)).tocsr()
        identity=sp.eye(self.d,format="csr")
        q=np.repeat(Q,self.nv); label=np.repeat(np.arange(4),self.nv)
        # Fortran column stacking, |ket><bra|.
        diff=(q[:,None]-q[None,:]).ravel(order="F")
        gamma=rates(K)[label[:,None],label[None,:]].ravel(order="F")/1000.
        L=(-1j*(sp.kron(identity,H)-sp.kron(H.T,identity))-sp.diags(gamma)).tocsr()
        plus=sp.kron(dipole(N),iv,format="csr");minus=plus.T.tocsr()
        self.idx={j:np.flatnonzero(diff==j) for j in range(-2,3)}
        self.L={j:L[ix,:][:,ix].tocsr() for j,ix in self.idx.items()}
        self.M={}
        for sign,mu in [(1,plus),(-1,minus)]:
            comm=(sp.kron(identity,mu)-sp.kron(mu.T,identity)).tocsr()
            for j,ix in self.idx.items():
                if j+sign in self.idx:
                    self.M[j,sign]=comm[self.idx[j+sign],:][:,ix].tocsr()
        # Thermal ground vibrational state, 295K; truncation is explicit.
        v=np.arange(n)
        p=np.exp(-MODES[0]*v[:,None]/(.69503476*temp)-MODES[1]*v[None,:]/(.69503476*temp))
        p=p.ravel()/p.sum()
        rho=np.zeros((self.d,self.d));rho[np.arange(self.nv),np.arange(self.nv)]=p
        self.rho=rho.ravel(order="F")[self.idx[0]].astype(complex)
        self.detect=minus.toarray().T.ravel(order="F")[self.idx[1]]
        assert np.linalg.norm(self.L[0]@self.rho)<1e-13
        self.mu=dipole(N)
    def linear(self,w,dt=1.,duration=400.):
        t=np.arange(0,duration+dt/2,dt)
        x=self.M[0,1]@self.rho
        y=expm_multiply(self.L[1],x,start=0,stop=t[-1],num=len(t),endpoint=True)@self.detect
        return integrate_transform(y,t,w-self.carrier,1)
    def finite(self,sector,scan,dt,sigma,t_tail=200.,wait=0.):
        # all six chronological permutations emerge from labeled field hierarchy;
        # no higher-order terms or phase cycling approximations.
        signs=SECTORS[sector]
        centers=np.stack([-scan-wait, np.full_like(scan,-wait),np.zeros_like(scan)]) if sector!="DQC" else np.stack([-scan,-scan,np.zeros_like(scan)])
        masks=list(range(1,8)); orders={m:sum(signs[j] for j in range(3) if m&(1<<j)) for m in masks}
        src={m: [(m^(1<<j),j,self.M[orders[m]-signs[j],signs[j]]) for j in range(3) if m&(1<<j)] for m in masks}
        states=[None]+[np.zeros((len(self.idx[orders[m]]),len(scan)),complex) for m in masks]
        def rhs(t,x):
            fields=np.exp(-.5*((t-centers)/sigma)**2)/(np.sqrt(2*np.pi)*sigma)
            out=[None]
            for m in masks:
                z=self.L[orders[m]]@x[m]
                for prev,j,op in src[m]:
                    if prev: z+=(op@x[prev])*fields[j][None,:]
                    else: z+=(op@self.rho)[:,None]*fields[j][None,:]
                out.append(z)
            return out
        start=np.floor((centers.min()-5*sigma)/dt)*dt
        t=np.arange(start,t_tail+dt*.1,dt)
        obs=np.empty((len(t),len(scan)),complex)
        for i,ti in enumerate(t):
            obs[i]=self.detect@states[7]
            if i==len(t)-1: break
            k1=rhs(ti,states)
            k2=rhs(ti+.5*dt,[None]+[states[m]+.5*dt*k1[m] for m in masks])
            k3=rhs(ti+.5*dt,[None]+[states[m]+.5*dt*k2[m] for m in masks])
            k4=rhs(ti+dt,[None]+[states[m]+dt*k3[m] for m in masks])
            for m in masks: states[m]+=dt/6*(k1[m]+2*k2[m]+2*k3[m]+k4[m])
        # Observation spans the overlap and emitted tail, with SI S4.3 filter.
        keep=t>=-4*sigma
        return t[keep],obs[keep].T
    def impulsive(self,sector,scan,t,wait=0.):
        signs=SECTORS[sector];q1=signs[0];q2=q1+signs[1]
        x=self.M[0,q1]@self.rho
        if sector=="DQC":
            x=self.M[q1,signs[1]]@x
            mat=expm_multiply(self.L[q2],x,start=0,stop=scan[-1],num=len(scan),endpoint=True).T
        else:
            mat=expm_multiply(self.L[q1],x,start=0,stop=scan[-1],num=len(scan),endpoint=True).T
            mat=self.M[q1,signs[1]]@mat
            if wait:mat=expm_multiply(self.L[q2]*wait,mat)
        mat=self.M[q2,signs[2]]@mat
        # Use transposed evolution on the readout, avoiding 3D trajectories.
        read=expm_multiply(self.L[1].T,self.detect.astype(complex),start=0,stop=t[-1],num=len(t),endpoint=True)
        return (read@mat).T

def integrate_transform(y,t,w,sign,axis=-1):
    # deterministic trapezoidal rule with actual time grid, not interpolated FFT.
    wt=np.ones(len(t));wt[[0,-1]]=.5
    F=np.exp(1j*sign*C*t[:,None]*w[None,:])*wt[:,None]*(t[1]-t[0])
    return np.moveaxis(np.moveaxis(y,axis,-1)@F,-1,axis)

def spectrum(model,sector,scan,freq1,freq3,dt,sigma,finite,wait=0):
    if finite:t,y=model.finite(sector,scan,dt,sigma,wait=wait)
    else:
        t=np.arange(0,200+dt/2,dt);y=model.impulsive(sector,scan,t,wait=wait)
    y=y*np.exp(-.5*((t-40)/100)**6)[None,:]
    det=integrate_transform(y,t,freq3-model.carrier,1)
    offset=(2 if sector=="DQC" else 1)*model.carrier
    z=integrate_transform(det,scan,freq1-offset,-1 if sector=="R" else 1,axis=0)
    return z.T

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--n",type=int,default=3)
    ap.add_argument("--dt",type=float,default=1.0);ap.add_argument("--scan-step",type=float,default=2.)
    ap.add_argument("--dqc-max",type=float,default=150.);ap.add_argument("--width",type=float,default=450.)
    ap.add_argument("--finite",action="store_true");ap.add_argument("--out",default="reproduction_impulsive")
    ap.add_argument("--grid",type=int,default=91);ap.add_argument("--N",type=int,default=13)
    args=ap.parse_args();out=Path(__file__).parent/args.out;out.mkdir(exist_ok=True)
    sigma=2*np.sqrt(np.log(2))/(C*args.width)
    K1=psd_repair(K0); f3=np.linspace(19500,21000,args.grid)
    f1={"R":f3,"NR":f3,"DQC":np.linspace(39000,42000,args.grid)}
    data={"omega3":f3,"omega1":f3,"omega2":f1["DQC"],"K_reported":K0,"K_psd":K1}
    summary={"settings":vars(args),"carrier_cm-1":CARRIER,"field_sigma_fs":sigma,
             "dipole_raise":dipole(args.N).tolist(),"model":{},"spectra":{}}
    for label,K in [("reported",K0),("psd",K1)]:
        print(label,"eigenvalues",np.linalg.eigvalsh(K),flush=True)
        m=Model(K,args.n,args.N);data[label+"_linear"]=m.linear(f3)
        summary["model"][label]={"covariance":K.tolist(),"eigenvalues":np.linalg.eigvalsh(K).tolist(),"rates":rates(K).tolist()}
        for sector in SECTORS:
            end=args.dqc_max if sector=="DQC" else 75.
            scan=np.linspace(0,end,round(end/args.scan_step)+1)
            z=spectrum(m,sector,scan,f1[sector],f3,args.dt,sigma,args.finite)
            data[label+"_"+sector]=z
            print(label,sector,"max",np.max(abs(z)),flush=True)
    for sec in ["linear",*SECTORS]:
        a,b=data["reported_"+sec],data["psd_"+sec]
        summary["spectra"][sec]={"complex_relative_l2":float(np.linalg.norm(b-a)/np.linalg.norm(a)),
                                  "real_relative_l2":float(np.linalg.norm((b-a).real)/np.linalg.norm(a.real)),
                                  "peak_abs_reported":float(np.abs(a).max()),"peak_abs_psd":float(np.abs(b).max())}
    np.savez_compressed(out/"spectra.npz",**data)
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    fig,axs=plt.subplots(3,3,figsize=(11.5,10),layout="constrained")
    for j,sec in enumerate(SECTORS):
        a=data["reported_"+sec].real;b=data["psd_"+sec].real; peak=np.max(abs(a)); diff=b-a
        for i,(z,title) in enumerate([(a/peak,"Reported rates"),(b/peak,"PSD-constrained"),(diff/peak,"Difference (PSD − reported)")]):
            ax=axs[i,j]
            im=ax.contourf(f1[sec],f3,z,levels=np.linspace(-1,1,33),cmap="RdBu_r",extend="both") if i<2 else ax.contourf(f1[sec],f3,z,levels=np.linspace(-max(.01,np.max(abs(z))),max(.01,np.max(abs(z))),33),cmap="RdBu_r",extend="both")
            ax.set_title(sec+" · "+title,fontsize=10)
            ax.set_xlabel(("Ω₂" if sec=="DQC" else "ω₁")+" (cm⁻¹)");ax.set_ylabel("ω₃ (cm⁻¹)")
            fig.colorbar(im,ax=ax,shrink=.72)
    fig.suptitle("Collini porphyrin J-aggregate · "+("finite Gaussian pulses" if args.finite else "impulsive benchmark")+"\nCommon normalization within each column; difference scaled separately")
    fig.savefig(out/"comparison.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,4),layout="constrained")
    norm=data["reported_linear"].real.max()
    for label in ("reported","psd"):ax.plot(f3,data[label+"_linear"].real/norm,label=label)
    ax.set(xlabel="Frequency (cm⁻¹)",ylabel="Absorption (normalized)");ax.legend()
    fig.savefig(out/"linear.png",dpi=160);plt.close(fig)
    print(json.dumps(summary["spectra"],indent=2),flush=True)
if __name__=="__main__":main()
