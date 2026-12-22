"""Mueller et al. JPCL 2018, DOI 10.1021/acs.jpclett.8b00541.
Fourth-order finite-pulse fluorescence-detected 2Q and 1Q-2Q.
Units: energy eV, time fs, covariance ps^-1. Run from anywhere.
"""
from pathlib import Path
from itertools import product
import argparse
import json
import numpy as np
from numba import njit, prange

OUT = Path(__file__).resolve().parent.parent / 'data/processed'
HBAR = .6582119569
CARRIER = 2.138
LABELS = ['g', 'erel', 'e', "e'", 'f', "f'"]
E = np.array([0, 2.020, 2.058, 2.203, 4.237, 4.382])
N = np.array([0, 1, 1, 1, 2, 2])
# source, destination, fs
REL = [(1,0,3.2e6),(2,1,10),(3,2,100),(4,2,200),
       (5,3,200),(5,4,100),(4,0,200),(5,0,200)]
TD = {(0,1):80,(0,2):10,(0,3):80,(0,4):80,(0,5):80,
      (1,2):10,(1,3):80,(2,3):80,(2,4):80,(3,5):80,(4,5):80}
MU = np.zeros((6,6))
for i,j,v in [(2,0,1),(3,0,.72),(4,2,2),(5,3,2)]:
    MU[i,j] = v
M = np.zeros((6,6))
for i,j,t in REL:
    M[j,i] += 1/t
    M[i,i] -= 1/t
W = np.r_[0., np.linalg.solve(-M[1:,1:].T, [1/3.2e6,0,0,0,0])]

def ground_cov(gamma):
    return gamma[0,1:,None]+gamma[0,None,1:]-gamma[1:,1:]

def rates(cov):
    c = np.pad(cov, ((1,0),(1,0)))
    return (c.diagonal()[:,None]+c.diagonal()[None,:]-2*c)/2

def covariances():
    # Literal Eq. 1, L_mn = P_m-P_n, coefficient 1/T.
    lit = np.zeros((5,5))
    for (i,j),t in TD.items():
        v = np.eye(6)[i]-np.eye(6)[j]
        u = v[1:]-v[0]
        lit += 1000/t*np.outer(u,u)
    # Counterfactual interpretation: T equals total pure coherence lifetime.
    # Unreported pairs get an 80 fs provisional value; low penalty for altering them.
    gamma = np.full((6,6),12.5)
    np.fill_diagonal(gamma,0)
    for (i,j),t in TD.items():
        gamma[i,j] = gamma[j,i] = 1000/t
    raw = ground_cov(gamma)
    # Weighted nearest PSD covariance with fixed diagonal by convex ADMM.
    # X-update is analytical; Z-update clips negative eigenvalues.
    w = np.ones((5,5))
    for i,j in product(range(5),repeat=2):
        if i!=j and tuple(sorted((i+1,j+1))) not in TD: w[i,j]=.01
    rho=.2
    z=np.diag(raw.diagonal()); u=np.zeros_like(z)
    for iteration in range(50000):
        x=(w*raw+rho*(z-u))/(w+rho)
        np.fill_diagonal(x,raw.diagonal())
        ev,v=np.linalg.eigh(x+u)
        new=(v*np.maximum(ev,0))@v.T
        u+=x-new
        primal=np.linalg.norm(x-new)
        dual=rho*np.linalg.norm(new-z)
        z=new
        if max(primal,dual)<1e-9: break
    else: raise RuntimeError("PSD ADMM did not converge")
    repaired=x
    assert np.linalg.eigvalsh(repaired).min() > -1e-7
    return {'literal':lit, 'total_unconstrained':raw, 'total_psd':repaired}

def hierarchy(target, gamma):
    # Keep only density components with excitation number = harmonic charge.
    signs = np.sign(target)
    orders = sorted(product(*(range(abs(x)+1) for x in target)), key=sum)
    states = {}
    for o in orders:
        charge = np.dot(o,signs)
        for i,j in product(range(6),repeat=2):
            if N[i]-N[j] == charge:
                states[o,i,j] = len(states)
    zero = (0,0,0)
    end = tuple(abs(x) for x in target)
    start = states[zero,0,0]
    end_ids = np.array([states[end,i,i] for i in range(6)])
    diag = np.zeros(len(states)+1,complex)
    src,dst,kind,coeff = [],[],[],[]
    def edge(a,b,k,c):
        src.append(a);dst.append(b);kind.append(k);coeff.append(c)
    for (o,i,j),a in states.items():
        if i != j:
            diag[a] = (-1j*(E[i]-E[j]-CARRIER*(N[i]-N[j]))/HBAR
                        + (M[i,i]+M[j,j])/2 - gamma[i,j]/1000)
        else:
            diag[a] = M[i,i]
            for k in range(6):
                if k != i and M[k,i] != 0:
                    edge(a,states[o,k,k],0,M[k,i])
        for p in range(3):
            if o[p] == end[p]: continue
            nxt = list(o);nxt[p]+=1;nxt=tuple(nxt)
            mu = MU if signs[p]>0 else MU.T
            for k in range(6):
                if mu[k,i]:
                    edge(a,states[nxt,k,j],p+1,-1j*mu[k,i]/HBAR)
                if mu[j,k]:
                    edge(a,states[nxt,i,k],p+1,1j*mu[j,k]/HBAR)
    # Exact integrated fluorescence rate during the simulated pulse train.
    edge(end_ids[1],len(states),0,1/3.2e6)
    return diag,np.array(src),np.array(dst),np.array(kind),np.array(coeff,complex),start,end_ids

@njit
def deriv(y, d, a,b,k,c, fields, result):
    for u in range(len(y)): result[u]=d[u]*y[u]
    for u in range(len(a)):
        result[b[u]] += c[u]*fields[k[u]]*y[a[u]]

@njit(parallel=True)
def integrate(delays, dt, pulse, pad_steps, d,a,b,k,c,start,end_ids,w):
    # pulse samples on half-step grid; delays exact multiples of dt.
    n = len(delays)
    out = np.empty((n,n),np.complex128)
    maxindex = len(pulse)-1
    for z in prange(n*n):
        i,j = z//n,z%n
        t2 = int(round(delays[i]/dt))
        t3 = int(round((delays[i]+delays[j])/dt))
        y = np.zeros(len(d),np.complex128);y[start]=1
        f = np.ones(4)
        k1=y.copy(); k2=y.copy(); k3=y.copy(); k4=y.copy(); temp=y.copy()
        for t in range(-pad_steps,t3+pad_steps):
            for stage in range(3):
                h = 2*t+stage+2*pad_steps
                for p,s in enumerate((0,t2,t3)):
                    idx=h-2*s
                    f[p+1]=pulse[idx] if 0<=idx<=maxindex else 0.
                if stage==0:
                    deriv(y,d,a,b,k,c,f,k1)
                    temp[:] = y+dt/2*k1
                elif stage==1:
                    deriv(temp,d,a,b,k,c,f,k2)
                    temp[:] = y+dt/2*k2
                    deriv(temp,d,a,b,k,c,f,k3)
                    temp[:] = y+dt*k3
                else:
                    deriv(temp,d,a,b,k,c,f,k4)
            y += dt/6*(k1+2*k2+2*k3+k4)
        val = y[-1]
        for p in range(6): val += w[p]*y[end_ids[p]]
        out[i,j]=val
    return out

def envelope(dt,fwhm=.22,order=4,pad=72,digitized=False):
    # Authors' measured spectrum unavailable. Approximate Fig. 1d intensity envelope.
    # Flat phase; Fourier transform sqrt(intensity); peak field amplitude = 1.
    t = np.arange(-pad,pad+dt/4,dt/2)
    energy = np.linspace(-2,2,4001)
    if digitized:
        laser=np.loadtxt(OUT/'mueller_laser_digitized.csv',delimiter=',',skiprows=1)
        amp=np.sqrt(np.interp(energy+CARRIER,laser[:,0],laser[:,1],left=0,right=0))
    else:
        amp = np.exp(-.5*np.log(2)*(2*energy/fwhm)**order)
    field = np.trapezoid(amp[None,:]*np.cos(t[:,None]*energy[None,:]/HBAR),energy,axis=1)
    return field/field.max(), int(round(pad/dt))

def fft(signal,target,step=3.,nfft=256):
    # Causal trapezoid at origin, no apodization, positive-frequency transform.
    w=np.ones(len(signal));w[0]=w[-1]=.5
    s=np.fft.fftshift(np.fft.ifft2(signal*w[:,None]*w[None,:],s=(nfft,nfft)))*nfft**2*step**2
    det=np.fft.fftshift(np.fft.fftfreq(nfft,step))*2*np.pi*HBAR
    if target=='2Q':
        return det+2*CARRIER,det+CARRIER,s.T
    return det+2*CARRIER,det+CARRIER,s

def metrics(s0,s1):
    a,b=s0.ravel(),s1.ravel()
    alpha=np.vdot(b,a)/np.vdot(b,b)
    return {'relative_L2_same_scale':float(np.linalg.norm(b-a)/np.linalg.norm(a)),
            'relative_L2_best_complex_scale':float(np.linalg.norm(alpha*b-a)/np.linalg.norm(a)),
            'peak_amplitude_ratio':float(np.max(abs(b))/np.max(abs(a))),
            'relative_real_L2_same_scale':float(np.linalg.norm(b.real-a.real)/np.linalg.norm(a.real))}

def run(dt=.75, fwhm=.22, tag='',digitized=False,pad_fs=72):
    OUT.mkdir(parents=True,exist_ok=True)
    cs=covariances()
    times=np.arange(0,91,3.)
    pulse,pad=envelope(dt,fwhm,pad=pad_fs,digitized=digitized)
    data={'delay_fs':times,'covariance_labels':LABELS[1:],'states':LABELS,
          'yield':W,'dt_fs':dt,'pulse_intensity_fwhm_eV':fwhm if not digitized else np.nan,'laser_digitized':digitized,
          'pulse_time_fs':np.arange(len(pulse))*dt/2-pad*dt,'pulse_envelope':pulse}
    report={'yield':dict(zip(LABELS,W.tolist())), 'dt_fs':dt, 'pad_fs':pad_fs,'fwhm_eV':fwhm if not digitized else None,'laser_digitized':digitized,
            'covariances':{}, 'spectra':{}}
    for name,cov in cs.items():
        g=rates(cov)
        data[name+'_covariance']=cov;data[name+'_pure_rates']=g
        report['covariances'][name]={'eigenvalues_ps^-1':np.linalg.eigvalsh(cov).tolist(),
                                    'ge_gf_ef_ps^-1':[g[0,2],g[0,4],g[2,4]],
                                    'rho_ef':float(cov[1,3]/np.sqrt(cov[1,1]*cov[3,3]))}
        for channel,target in [('2Q',(2,-1,-1)),('1Q2Q',(1,1,-2))]:
            print(name,channel,flush=True)
            h=hierarchy(target,g)
            signal=integrate(times,dt,pulse,pad,*h,W)
            x,y,s=fft(signal,channel)
            data[name+'_'+channel+'_time']=signal
            data[name+'_'+channel+'_spectrum']=s
            data['energy_2Q_eV']=x;data['energy_1Q_eV']=y
    ix=(x>=4.0)&(x<=4.6);iy=(y>=1.95)&(y<=2.35)
    for channel in ['2Q','1Q2Q']:
        report['spectra'][channel]={}
        for a,b in [('total_unconstrained','total_psd'),('literal','total_psd')]:
            s0=data[a+'_'+channel+'_spectrum'][np.ix_(iy,ix)]
            s1=data[b+'_'+channel+'_spectrum'][np.ix_(iy,ix)]
            report['spectra'][channel][a+'__'+b]=metrics(s0,s1)
        for name in cs:
            s=data[name+'_'+channel+'_spectrum'][np.ix_(iy,ix)]
            j,i=np.unravel_index(abs(s).argmax(),s.shape)
            report['spectra'][channel][name+'_peak_eV']=[float(x[ix][i]),float(y[iy][j])]
    np.savez_compressed(OUT/('mueller_spectra'+tag+'.npz'),**data)
    (OUT/('mueller_metrics'+tag+'.json')).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
    return data,report

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dt',type=float,default=.75);p.add_argument('--fwhm',type=float,default=.22)
    p.add_argument('--pad',type=float,default=72);p.add_argument('--tag',default='');p.add_argument('--digitized',action='store_true')
    args=p.parse_args()
    run(args.dt,args.fwhm,args.tag,args.digitized,args.pad)
