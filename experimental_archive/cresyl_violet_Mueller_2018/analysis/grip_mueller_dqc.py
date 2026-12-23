"""Müller spectral comparison: literal published Lindblad model vs its identity
projection; separate synthetic-rate GRIP benchmark and cross-channel transfer.

Copy into experimental_archive/cresyl_violet_Mueller_2018/analysis/ and run:
  OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=2 python grip_mueller_dqc.py
  OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=2 python grip_mueller_dqc.py --digitized
The latter requires the local (not publicly archived) digitized laser CSV.
Default uses the previously documented super-Gaussian envelope, not an exact
reproduction of the digitized-input fit. The archived coordinates are rounded
to 3 decimals, and are evaluated without re-fitting. Set --refit to optimize
under the envelope actually used, for a separately labeled sensitivity test.
Outputs contain model-generated responses, no measured arrays. The source
model is reproduce_mueller.py and grip_mueller.py at commit a7bc780.
"""
from pathlib import Path
import os, sys, json, argparse, tempfile, subprocess, ctypes
from types import ModuleType
import numpy as np
from scipy.optimize import least_squares
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Standalone copy can also use a sibling upstream/analysis checkout.
here = Path(__file__).resolve().parent
if not (here/"grip_mueller.py").exists():
    sys.path.insert(0, str(here/"upstream/analysis"))
try:
    import numba
    HAVE_NUMBA = True
except ImportError:
    # Only the two existing archive modules use these decorators. This permits
    # loading their model definitions; RK4 below is replaced with C++.
    HAVE_NUMBA = False
    stub=ModuleType("numba"); stub.njit=lambda *a,**k: a[0] if a else lambda f:f
    stub.prange=range; sys.modules["numba"]=stub
import reproduce_mueller as r
import grip_mueller as g
if not HAVE_NUMBA: del sys.modules["numba"]

# Exact transcription of the archive's sparse RK4 stage update. Fallback if
# numba is unavailable. Both tangent and unpruned solves run independently.
CPP=r"""
#include <complex>
#include <vector>
#include <cmath>
#include <algorithm>
using Z=std::complex<double>;
extern "C" void integrate_cpp(
    int n, const double* delays, double dt, int pad, int pulselen,
    const double* pulse, int ns, int ne, int nq,
    const Z* d, const long* a, const long* b, const long* k, const Z* c,
    int start, const long* ends, const double* dd, const double* w, Z* out) {
#pragma omp parallel for schedule(dynamic)
  for (int z=0;z<n*n;z++) {
    int i=z/n,j=z%n;
    int t2=std::lround(delays[i]/dt),t3=std::lround((delays[i]+delays[j])/dt);
    int nn=nq*ns;
    std::vector<Z> y(nn,0),k1(nn),k2(nn),k3(nn),k4(nn),tmp(nn);
    y[start]=1.;
    double f[4]={1.,0.,0.,0.};
    int shifts[3]={0,t2,t3};
    auto fields = [&](int h) {
       for(int p=0;p<3;p++){int idx=h-2*shifts[p];f[p+1]=idx>=0&&idx<pulselen?pulse[idx]:0.;}
    };
    auto deriv = [&](const Z* yy, Z* dy) {
      for(int q=0;q<nq;q++){
        int o=q*ns;
        for(int u=0;u<ns;u++){
          dy[o+u]=d[u]*yy[o+u];
          if(q>0) dy[o+u]+=dd[u*3+q-1]*yy[u];
        }
        for(int u=0;u<ne;u++)dy[o+b[u]]+=c[u]*f[k[u]]*yy[o+a[u]];
      }
    };
    for(int t=-pad;t<t3+pad;t++){
      int h=2*t+2*pad;
      fields(h);deriv(y.data(),k1.data());
      for(int u=0;u<nn;u++)tmp[u]=y[u]+(dt/2.)*k1[u];
      fields(h+1);deriv(tmp.data(),k2.data());
      for(int u=0;u<nn;u++)tmp[u]=y[u]+(dt/2.)*k2[u];
      deriv(tmp.data(),k3.data());
      for(int u=0;u<nn;u++)tmp[u]=y[u]+dt*k3[u];
      fields(h+2);deriv(tmp.data(),k4.data());
      for(int u=0;u<nn;u++)y[u]+=(dt/6.)*(k1[u]+2.*k2[u]+2.*k3[u]+k4[u]);
    }
    for(int q=0;q<nq;q++){
      int o=q*ns; Z v=y[o+ns-1];
      for(int p=0;p<6;p++)v+=w[p]*y[o+ends[p]];
      out[q*n*n+z]=v;
    }
  }
}
"""
_lib=None
_tmp=None
def cpp_integrate(delays,dt,pulse,pad,d,a,b,k,c,start,ends,dd,w,nq):
    global _lib,_tmp
    if _lib is None:
        os.environ.setdefault("OMP_NUM_THREADS","2")
        _tmp=tempfile.TemporaryDirectory()
        p=Path(_tmp.name);(p/"rk.cpp").write_text(CPP)
        subprocess.run(["g++","-O3","-std=c++17","-shared","-fPIC","-fopenmp",
                        str(p/"rk.cpp"),"-o",str(p/"rk.so")],check=True)
        _lib=ctypes.CDLL(str(p/"rk.so")).integrate_cpp
        I,D,P=ctypes.c_int,ctypes.c_double,ctypes.c_void_p
        _lib.argtypes=[I,P,D,I,I,P,I,I,I,P,P,P,P,P,I,P,P,P,P]
        _lib.restype=None
    arr=lambda x,dtype: np.ascontiguousarray(x,dtype=dtype)
    delays,pulse,dd,w=(arr(x,np.float64) for x in [delays,pulse,dd,w])
    d,c=(arr(x,np.complex128) for x in [d,c])
    a,b,k,ends=(arr(x,np.int64) for x in [a,b,k,ends])
    out=np.empty((nq,len(delays),len(delays)),np.complex128)
    ptr=lambda x: x.ctypes.data
    _lib(len(delays),ptr(delays),dt,pad,len(pulse),ptr(pulse),len(d),len(a),nq,
         ptr(d),ptr(a),ptr(b),ptr(k),ptr(c),start,ptr(ends),ptr(dd),ptr(w),ptr(out))
    return out

CHANNELS=g.CHANNELS
ARCHIVED={"2Q":np.array([-1.,1.,.460]),"1Q2Q":np.array([.303,1.,.494]),
          "joint":np.array([-.557,1.,.468])}
FULL=10
class Model:
    def __init__(self,dt,digitized,delays=None):
        self.dt=dt
        self.delays=np.arange(0,91,3.) if delays is None else delays
        self.pulse,self.pad=r.envelope(dt,pad=144,digitized=digitized)
        self.graphs={ch:g.graph(v) for ch,v in CHANNELS.items()}
        self.cache={}
        self.ref={ch:self.forward(g.X0,ch)[0] for ch in CHANNELS}
        self.norm={ch:np.linalg.norm(s) for ch,s in self.ref.items()}
    def fourier(self,s,ch):
        x,y,S=r.fft(s,ch)
        ix=(x>=4)&(x<=4.6);iy=(y>=1.95)&(y<=2.35)
        self.x=x[ix];self.y=y[iy]
        return S[np.ix_(iy,ix)]
    def forward(self,x,ch):
        x=np.asarray(x)
        key=(ch,x.tobytes())
        if key in self.cache:return self.cache[key]
        d,a,b,k,c,start,ends,dd=self.graphs[ch]
        d=d+dd@(x-g.X0)
        if HAVE_NUMBA:
            t=g.solve_tangent(self.delays,self.dt,self.pulse,self.pad,d,a,b,k,c,start,ends,dd,r.W)
        else:
            t=cpp_integrate(self.delays,self.dt,self.pulse,self.pad,d,a,b,k,c,start,ends,dd,r.W,4)
        S=self.fourier(t[0],ch)
        J=np.stack([self.fourier(t[q],ch) for q in range(1,4)],axis=-1)
        self.cache[key]=(S,J)
        if len(self.cache)>40:self.cache.pop(next(iter(self.cache)))
        return S,J
    def full(self,C,ch):
        h=r.hierarchy(CHANNELS[ch],r.rates(C))
        if HAVE_NUMBA:
            t=r.integrate(self.delays,self.dt,self.pulse,self.pad,*h,r.W)
        else:
            t=cpp_integrate(self.delays,self.dt,self.pulse,self.pad,*h,np.zeros((len(h[0]),3)),r.W,1)[0]
        return self.fourier(t,ch)
    def evaluate(self,x,chs):
        D=[];J=[]
        for ch in chs:
            s,j=self.forward(x,ch)
            s=(s-self.ref[ch]).ravel()/self.norm[ch]
            j=j.reshape(-1,3)/self.norm[ch]
            D.extend([s.real,s.imag]);J.extend([j.real,j.imag])
        return np.concatenate(D)/np.sqrt(len(chs)),np.concatenate(J)/np.sqrt(len(chs))

def eig(G):
    w,v=np.linalg.eigh(G)
    return {"eigenvalues":w.tolist(),"eigenvectors_columns":v.tolist(),"condition_number":float(w[-1]/w[0])}
def peak(s,m):
    j,i=np.unravel_index(abs(s).argmax(),s.shape)
    return [float(m.x[i]),float(m.y[j])]
def details(s0,s1,m):
    a=r.metrics(s0,s1)
    a.update({"reference_peak_eV":peak(s0,m),"comparison_peak_eV":peak(s1,m)})
    return a
def m_fig(m,maps,out):
    fig,ax=plt.subplots(2,4,figsize=(11.3,5.15),sharex=True,sharey=True,layout="constrained")
    for i,ch in enumerate(CHANNELS):
        A=maps[ch]; ref=A["counterfactual"]
        diff=(A["joint"]-ref).real
        norm=np.max(abs(ref)); scale=max(1.,np.max(abs(A["joint"].real))/norm)
        ds=np.max(abs(diff))/norm
        for j,(key,title) in enumerate([("literal","Published jumps (magnified)"),("counterfactual","Counterfactual rates"),("joint","Joint GRIP"),("difference","GRIP − counterfactual")]):
            s=diff if key=="difference" else A[key].real
            # Literal is feasible, not a target of the counterfactual fit.
            # Explicitly magnify this separate model for legibility.
            magnification=norm/np.max(abs(A["literal"]))
            if key=="literal":s=s*magnification
            im=ax[i,j].pcolormesh(m.x,m.y,s/norm,vmin=-ds if j==3 else -scale,vmax=ds if j==3 else scale,cmap="RdBu_r",shading="auto",rasterized=True)
            if i==0:ax[i,j].set_title(title,fontsize=10)
            if j==0:ax[i,j].set_ylabel(("2Q" if ch=="2Q" else "1Q–2Q")+"  $E_{1Q}$ (eV)")
            if i==1:ax[i,j].set_xlabel("$E_{2Q}$ (eV)")
            if j in (2,3):
                cb=fig.colorbar(im,ax=ax[i,:3] if j==2 else ax[i,3],shrink=.85,pad=.02)
                cb.set_label("Re $S/A_0$" if j==2 else r"Re $\Delta S/A_0$",fontsize=8)
            if j==0:
                ax[i,j].text(.04,.96,f"PSD; identity under GRIP\n×{magnification:.1f} for visibility",transform=ax[i,j].transAxes,va="top",fontsize=7.8,bbox=dict(facecolor="white",alpha=.9,edgecolor="none",pad=2))
    fig.savefig(out/"grip_mueller_dqc_spectra.pdf")
    fig.savefig(out/"grip_mueller_dqc_spectra.png",dpi=180)
    plt.close(fig)
def transfer_fig(m,maps,out,refit=False):
    fig,ax=plt.subplots(2,3,figsize=(8.4,5.1),sharex=True,sharey=True,layout="constrained")
    for i,ch in enumerate(CHANNELS):
        A=maps[ch]; ref=A["counterfactual"]
        norm=np.max(abs(ref))
        diffs=[(A[name]-ref).real/norm for name in ["2Q","1Q2Q","joint"]]
        mx=max(np.max(abs(d)) for d in diffs)
        for j,d in enumerate(diffs):
            im=ax[i,j].pcolormesh(m.x,m.y,d,vmin=-mx,vmax=mx,cmap="RdBu_r",shading="auto",rasterized=True)
            if i==0:ax[i,j].set_title(["2Q-only GRIP","1Q–2Q-only GRIP","Joint GRIP"][j],fontsize=10)
            if i==1:ax[i,j].set_xlabel("$E_{2Q}$ (eV)")
            if j==0:ax[i,j].set_ylabel(("2Q" if ch=="2Q" else "1Q–2Q")+"  $E_{1Q}$ (eV)")
            err=np.linalg.norm(A[["2Q","1Q2Q","joint"][j]]-ref)/np.linalg.norm(ref)
            label=("Held out\n" if (i,j) in [(0,1),(1,0)] else "In sample\n") if refit else ("Cross-channel\n" if (i,j) in [(0,1),(1,0)] else "Fit-channel(s)\n")
            ax[i,j].text(.04,.96,label+f"$\\Vert\\Delta S\\Vert/\\Vert S_0\\Vert$={100*err:.2f}%",transform=ax[i,j].transAxes,va="top",fontsize=8,bbox=dict(facecolor="white",alpha=.9,edgecolor="none",pad=2))
        cb=fig.colorbar(im,ax=ax[i,:],shrink=.8,pad=.02);cb.set_label("Re $\\Delta S/A_0$",fontsize=8)
    fig.savefig(out/("grip_mueller_dqc_transfer_refit.pdf" if refit else "grip_mueller_dqc_transfer.pdf"))
    fig.savefig(out/("grip_mueller_dqc_transfer_refit.png" if refit else "grip_mueller_dqc_transfer.png"),dpi=180)
    plt.close(fig)

def run(out,digitized=False,refit=False,validate=True):
    out.mkdir(parents=True,exist_ok=True)
    m=Model(.75,digitized)
    C=r.covariances(); L=C["literal"];R=C["total_unconstrained"]
    assert np.linalg.eigvalsh(L).min()>0 and np.linalg.eigvalsh(R).min()<0
    # A projection of a feasible reference has a zero-distance solution: identity.
    # No need to optimize it; PSD verification and exact reuse suffice.
    coords={k:v.copy() for k,v in ARCHIVED.items()}
    maps={};data={"E2Q_eV":m.x,"E1Q_eV":m.y,"literal_covariance":L,
                  "counterfactual_covariance":R,"active_correlations_reference":g.X0}
    report={"scope":"Synthetic model-generated fluorescence (phase-cycled) 2Q and 1Q-2Q maps. Literal literature model feasible; repair identity. Counterfactual fixed-variance projection is separate; no inferred experimental noise or correlations.",
            "source_commit":"a7bc780e47232cef65ffd761334504fd9d5fd4a3",
            "paper_doi":"10.1021/acs.jpclett.8b00541",
            "pulse":"local digitized intensity + flat phase" if digitized else "analytic intensity super-Gaussian, order 4, FWHM 0.22 eV, flat phase",
            "fit_coordinates":"Archived digitized-input nonlinear fits, rounded to 3 decimals, from grip_mueller_notes.md, evaluated without reoptimization under selected pulse.",
            "dt_fs":m.dt,"pad_fs":144,"delay_fs":m.delays.tolist(),
            "metric_weighting":"dimensionless normalized complex L2 per channel using each counterfactual reference norm. Additive metric = sum, original joint RMS = sum/2. No noise estimation.",
            "integrator":"original Numba" if HAVE_NUMBA else "C++ equivalent sparse RK4",
            "literal_cov_eig_ps-1":np.linalg.eigvalsh(L).tolist(),
            "counterfactual_cov_eig_ps-1":np.linalg.eigvalsh(R).tolist(),
            "archived_coords":{k:x.tolist() for k,x in coords.items()},
            "repair_cov_eig_ps-1":{k:np.linalg.eigvalsh(g.completion(x)).tolist() for k,x in coords.items()},
            "channels":{},"metric":{},"validation":{}}
    if refit:
        report["refit"]={}
        for k,x in coords.items():
            chs=list(CHANNELS) if k=="joint" else [k]
            sol=least_squares(lambda x:m.evaluate(x,chs)[0],np.clip(x,-1+1e-9,1-1e-9),
                    jac=lambda x:m.evaluate(x,chs)[1],bounds=(-1,1),gtol=1e-11,ftol=1e-11,xtol=1e-11,max_nfev=100)
            report["refit"][k]={"coords":sol.x.tolist(),"objective":float(np.sqrt(2*sol.cost)),"converged":bool(sol.success),"optimality":float(sol.optimality)}
            print("Refit",k,report["refit"][k],flush=True)
    for ch in CHANNELS:
        lit=m.full(L,ch);ref=m.ref[ch]
        A=maps[ch]={"literal":lit,"counterfactual":ref,"literal_projected":lit.copy()}
        for k,x in coords.items():A[k]=m.forward(x,ch)[0]
        data[f"{ch}_jac_counterfactual"]=m.forward(g.X0,ch)[1]
        for k,s in A.items():data[f"{ch}_{k}"]=s
        report["channels"][ch]={"literal_to_identity":details(lit,A["literal_projected"],m),
                    "literal_vs_counterfactual_rate_convention":details(lit,ref,m),
                    "literal_vs_joint_GRIP_different_covariance_diagonal":details(lit,A["joint"],m),
                    "literal_display_magnification":float(np.max(abs(ref))/np.max(abs(lit))),
                    "counterfactual_vs_archived_grip":{k:details(ref,s,m) for k,s in A.items() if k in coords}}
        print(ch,report["channels"][ch],flush=True)
        if refit:
            report["channels"][ch]["counterfactual_vs_refit_grip"]={}
            for k,record in report["refit"].items():
                s=m.forward(np.array(record["coords"]),ch)[0]
                report["channels"][ch]["counterfactual_vs_refit_grip"][k]=details(ref,s,m)
                data[f"{ch}_refit_{k}"]=s
        if validate:
            full=m.full(R,ch)
            err=np.linalg.norm(full-ref)/np.linalg.norm(ref);assert err<1e-10
            # Compare tangent analytic derivative to centered finite difference in the full solver.
            der=[]
            for q,pair in enumerate(g.ACTIVE):
                s=[]
                for sign in [-1.,+1.]:
                    C1=R.copy();i,j=pair
                    C1[i,j]+=sign*1e-4*g.SCALE[i,j];C1[j,i]=C1[i,j]
                    s.append(m.full(C1,ch))
                der.append((s[1]-s[0])/2e-4)
            a=m.forward(g.X0,ch)[1]
            rel=np.linalg.norm(np.stack(der,axis=-1)-a)/np.linalg.norm(a);assert rel<1e-5
            report["validation"][ch]={"full_vs_reduced_relative":float(err),"central_difference_jac_relative":float(rel)}
            print("Validation",ch,report["validation"][ch],flush=True)
    for loc,point in [("counterfactual",g.X0),("joint_GRIP",coords["joint"])]:
        gs={}
        for ch in CHANNELS:
            J=m.evaluate(point,[ch])[1]
            gs[ch]=J.T@J
        Gsum=sum(gs.values())
        rec={ch:{"matrix":G.tolist(),**eig(G)} for ch,G in {**gs,"sum":Gsum,"joint_RMS":Gsum/2}.items()}
        rec["cross_weakest_mode_information"]={}
        for ch,other in [("2Q","1Q2Q"),("1Q2Q","2Q")]:
            w,v=np.linalg.eigh(gs[ch]);v=v[:,0]
            own=v@gs[ch]@v;add=v@gs[other]@v
            rec["cross_weakest_mode_information"][ch]={"v":v.tolist(),"original_information":float(own),"added_information":float(add),"sum_ratio":float((own+add)/own)}
        # Joint projected point on r_ef=1. Restriction to face, not unrestricted tangent cone.
        if loc=="joint_GRIP":
            rec["joint_face_conditioning"]={ch:eig(G[np.ix_([0,2],[0,2])]) for ch,G in {**gs,"sum":Gsum,"joint_RMS":Gsum/2}.items()}
        report["metric"][loc]=rec
        print("Metric",loc,rec,flush=True)
    if validate:
        mf=Model(.375,digitized)
        for ch in CHANNELS:
            ss,jj=m.forward(coords["joint"],ch);sf,jf=mf.forward(coords["joint"],ch)
            rel=np.linalg.norm(sf-ss)/np.linalg.norm(sf)
            dr=np.linalg.norm(jf-jj)/np.linalg.norm(jf)
            # Previous step refinement in the archived code is far more stringent;
            # here report the actual fallback result and check sub-percent stability.
            assert rel<1e-3 and dr<1e-3
            report["validation"][ch].update({"half_dt_spectrum_relative":float(rel),"half_dt_tangent_relative":float(dr)})
    report["joint_RMS_error_by_fit"]={k:float(np.sqrt(np.mean([np.linalg.norm(maps[ch][k]-maps[ch]["counterfactual"])**2/np.linalg.norm(maps[ch]["counterfactual"])**2 for ch in CHANNELS]))) for k in coords}
    report["null_directions"]="All seven inactive off-diagonal coordinates have zero derivative in this hierarchy for both channels; joint rank is at most three. No claim of lifting these exact nulls."
    np.savez_compressed(out/"grip_mueller_dqc_spectra.npz",**data)
    (out/"grip_mueller_dqc_summary.json").write_text(json.dumps(report,indent=2)+"\n")
    m_fig(m,maps,out);transfer_fig(m,maps,out)
    if refit:
        fitmaps={ch:{"counterfactual":maps[ch]["counterfactual"],
                    **{k:data[f"{ch}_refit_{k}"] for k in coords}} for ch in CHANNELS}
        transfer_fig(m,fitmaps,out,refit=True)
    print("Done",out,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=r.OUT)
    p.add_argument("--digitized",action="store_true")
    p.add_argument("--refit",action="store_true")
    p.add_argument("--skip-validation",action="store_true")
    a=p.parse_args()
    run(a.out,a.digitized,a.refit,not a.skip_validation)
