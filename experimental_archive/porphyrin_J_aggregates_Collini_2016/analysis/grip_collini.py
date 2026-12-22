"""Fixed-diagonal GRIP analysis of the Collini phenomenological rate model.
Analytic differentiated finite-pulse cubic hierarchy with two vibrations.
No original experimental arrays or calibrated noise covariance.
"""
from pathlib import Path
import json,argparse,time
import numpy as np
from scipy.optimize import minimize
from reproduce_collini import Model,K0,Q,C,SECTORS,rates,psd_repair,spectrum,integrate_transform

OUT=Path(__file__).parent/'grip_results'
PAIRS=[(0,1),(0,2),(1,2)]
D=K0.diagonal().copy();SCALE=np.sqrt(D[:,None]*D[None,:])
X0=np.array([K0[i,j]/SCALE[i,j] for i,j in PAIRS])
NAMES=['1–3','1–f','3–f']
CHANNELS=['R','NR','DQC']

def cov(x):
    mat=np.diag(D)
    for v,(i,j) in zip(x,PAIRS):mat[i,j]=mat[j,i]=v*SCALE[i,j]
    return mat

def coords(k):return np.array([k[i,j]/SCALE[i,j] for i,j in PAIRS])
def det(x):
    a,b,c=x
    return 1+2*a*b*c-a*a-b*b-c*c
def detjac(x):
    a,b,c=x
    return np.array([2*b*c-2*a,2*a*c-2*b,2*a*b-2*c])
def frobenius(c):
    y=c.copy();dy=np.zeros_like(c)
    for _ in range(100000):
        a=y-dy;ev,V=np.linalg.eigh(a);z=(V*np.maximum(ev,0))@V.T
        dy=z-a;old=y;y=z.copy();np.fill_diagonal(y,D)
        if np.linalg.norm(y-old)<1e-11 and np.linalg.eigvalsh(y).min()>-1e-9:break
    else:raise RuntimeError('Dykstra did not converge')
    return y

class Forward:
    def __init__(self,n=3,dt=1.5,scan_step=3.,grid=91):
        self.dt=dt;self.n=n;self.scan_step=scan_step;self.grid=grid
        self.m=Model(K0,n)
        self.sigma=2*np.sqrt(np.log(2))/(C*450)
        self.f3=np.linspace(19500,21000,grid)
        self.f1={ch:(np.linspace(39000,42000,grid) if ch=='DQC' else self.f3) for ch in CHANNELS}
        self.scans={ch:np.linspace(0,150 if ch=='DQC' else 75,round((150 if ch=='DQC' else 75)/scan_step)+1) for ch in CHANNELS}
        self.cache={};self.ref={};self.norm={};self.count=0
        lab=np.repeat(np.arange(4),self.m.nv)
        self.dd={}
        for q,ix in self.m.idx.items():
            lab1=np.broadcast_to(lab[:,None],(self.m.d,self.m.d)).ravel(order='F')[ix]
            lab2=np.broadcast_to(lab[None,:],(self.m.d,self.m.d)).ravel(order='F')[ix]
            self.dd[q]=np.stack([((lab1==i+1)&(lab2==j+1)|(lab1==j+1)&(lab2==i+1))*SCALE[i,j]/1000 for i,j in PAIRS],axis=1)
        # exact derivative of diagonal dissipator; same dimensions as state-space block.
        for ch in CHANNELS:
            s,j=self.forward(X0,ch);self.ref[ch]=s;self.norm[ch]=np.linalg.norm(s)
    def time_tangent(self,x,ch):
        m=self.m;dt=self.dt;scan=self.scans[ch];sigma=self.sigma;ns=len(scan)
        signs=SECTORS[ch];masks=range(1,8)
        centers=np.stack([-scan,np.zeros_like(scan),np.zeros_like(scan)]) if ch!='DQC' else np.stack([-scan,-scan,np.zeros_like(scan)])
        orders={u:sum(signs[j] for j in range(3) if u&(1<<j)) for u in masks}
        src={u:[(u^(1<<j),j,m.M[orders[u]-signs[j],signs[j]]) for j in range(3) if u&(1<<j)] for u in masks}
        # columns: 4 blocks, forward + 3 tangent states.
        states=[None]+[np.zeros((len(m.idx[orders[u]]),ns*4),complex) for u in masks]
        delta={q:dd@(x-X0) for q,dd in self.dd.items()}
        # precompute propagated sources and pulse fields
        start=np.floor((centers.min()-5*sigma)/dt)*dt
        t=np.arange(start,200+dt*.1,dt)
        ft=np.exp(-.5*((start+np.arange(2*len(t)-1)[:,None,None]*dt/2-centers[None,:,:])/sigma)**2)/(np.sqrt(2*np.pi)*sigma)
        fields=np.tile(ft,(1,1,4))
        src0={(u,j):(op@m.rho)[:,None] for u in masks for prev,j,op in src[u] if prev==0}
        def rhs(k,y):
            out=[None]
            for u in masks:
                q=orders[u];z=m.L[q]@y[u]+delta[q][:,None]*y[u]
                for j in range(3):
                    z[:,(j+1)*ns:(j+2)*ns]+=self.dd[q][:,j,None]*y[u][:,:ns]
                for prev,j,op in src[u]:
                    if prev:z+=(op@y[prev])*fields[k,j,None,:]
                    else:z[:,:ns]+=src0[u,j]*ft[k,j,None,:]
                out.append(z)
            return out
        obs=np.empty((len(t),4*ns),complex)
        for i,ti in enumerate(t):
            obs[i]=m.detect@states[7]
            if i==len(t)-1:break
            k1=rhs(2*i,states)
            k2=rhs(2*i+1,[None]+[states[u]+.5*dt*k1[u] for u in masks])
            k3=rhs(2*i+1,[None]+[states[u]+.5*dt*k2[u] for u in masks])
            k4=rhs(2*i+2,[None]+[states[u]+dt*k3[u] for u in masks])
            for u in masks:states[u]+=dt/6*(k1[u]+2*k2[u]+2*k3[u]+k4[u])
        keep=t>=-4*sigma
        return t[keep],obs[keep].T.reshape(4,ns,-1)
    def forward(self,x,ch):
        key=(ch,np.round(x,14).tobytes())
        if key in self.cache:return self.cache[key]
        t,y=self.time_tangent(x,ch)
        y=y*np.exp(-.5*((t-40)/100)**6)[None,None,:]
        z=integrate_transform(y,t,self.f3-self.m.carrier,1,axis=-1)
        offset=(2 if ch=='DQC' else 1)*self.m.carrier
        z=integrate_transform(z,self.scans[ch],self.f1[ch]-offset,-1 if ch=='R' else 1,axis=1)
        z=z.transpose(0,2,1)
        result=(z[0],np.moveaxis(z[1:],0,-1));self.cache[key]=result
        self.count+=1
        if len(self.cache)>60:self.cache.pop(next(iter(self.cache)))
        return result
    def evaluate(self,x,chs):
        rr=[];jj=[]
        for ch in chs:
            s,j=self.forward(x,ch);a=(s-self.ref[ch]).ravel()/self.norm[ch];b=j.reshape(-1,3)/self.norm[ch]
            rr.extend([a.real,a.imag]);jj.extend([b.real,b.imag])
        return np.concatenate(rr)/np.sqrt(len(chs)),np.concatenate(jj)/np.sqrt(len(chs))
    def err(self,x,chs):return float(np.linalg.norm(self.evaluate(x,chs)[0]))

def solve(fun,jac,start):
    return minimize(fun,start,jac=jac,method='SLSQP',bounds=[(-1,1)]*3,
                    constraints=[{'type':'ineq','fun':det,'jac':detjac}],
                    options={'ftol':2e-11,'maxiter':50})

def main(n=3,dt=1.5,scan_step=3.,grid=91):
    OUT.mkdir(exist_ok=True)
    m=Forward(n,dt,scan_step,grid)
    validations={}
    for ch in CHANNELS:
        s,j=m.forward(X0,ch)
        ref=spectrum(Model(K0,n),ch,m.scans[ch],m.f1[ch],m.f3,dt,m.sigma,True)
        err=np.linalg.norm(s-ref)/np.linalg.norm(ref)
        # check all 3 derivative columns against independent undifferentiated solver
        jj=[]
        for q in range(3):
            dx=np.eye(3)[q]*1e-4
            v=[spectrum(Model(cov(X0+sign*dx),n),ch,m.scans[ch],m.f1[ch],m.f3,dt,m.sigma,True) for sign in [-1,1]]
            jj.append((v[1]-v[0])/2e-4)
        errj=np.linalg.norm(np.stack(jj,axis=-1)-j)/np.linalg.norm(j)
        assert err<1e-10 and errj<1e-6,(ch,err,errj)
        validations[ch]={'reference_relative_error':float(err),'jacobian_relative_error':float(errj)}
        print('validation',ch,validations[ch],flush=True)
    xf=coords(frobenius(K0));xprior=coords(psd_repair(K0))
    base={'frobenius':xf,'fixed_SQ_prior':xprior}
    settings={'n':n,'dt':dt,'scan_step':scan_step,'grid':grid,'fixed_diagonal_ps^-1':D.tolist(),
              'reference_correlations':X0.tolist(),'coordinates':NAMES,
              'weighting':'equal relative complex L2 per channel; joint RMS; no noise calibration'}
    report={'settings':settings,'validation':validations,'baseline':{},'fits':{}}
    data={'K_reported':K0,'omega3':m.f3,'omega1':m.f1['R'],'omega2':m.f1['DQC']}
    def result(x,chs):
        k=cov(x);eigs=np.linalg.eigvalsh(k)
        return {'x':x.tolist(),'covariance':k.tolist(),'covariance_eigenvalues':eigs.tolist(),
                'errors':{ch:m.err(x,[ch]) for ch in CHANNELS},'joint':m.err(x,CHANNELS),
                'objective':m.err(x,chs)}
    for name,x in base.items():
        report['baseline'][name]=result(x,CHANNELS)
        data[name+'_covariance']=cov(x)
    for ch in CHANNELS:data['ref_'+ch]=m.ref[ch]
    print('baseline',report['baseline'],flush=True)
    for name,chs in [(ch,[ch]) for ch in CHANNELS]+[('joint',CHANNELS)]:
        print('fit',name,flush=True)
        _,J=m.evaluate(X0,chs);G=J.T@J;ev,V=np.linalg.eigh(G)
        lin=solve(lambda x:50*(x-X0)@G@(x-X0),lambda x:100*G@(x-X0),xf)
        assert lin.success and det(lin.x)>-1e-8,lin
        def fn(x):r,j=m.evaluate(x,chs);return 50*(r@r)
        def jac(x):r,j=m.evaluate(x,chs);return 100*j.T@r
        # optimize one start, cross-check independent start close to earlier baseline.
        sols=[]
        for init in [lin.x,xf]:
            sol=solve(fn,jac,init);sols.append(sol)
            print('  nonlinear',sol.success,sol.nit,np.sqrt(sol.fun/50),det(sol.x),flush=True)
        sol=min([s for s in sols if s.success and det(s.x)>-1e-8],key=lambda s:s.fun)
        rec={'metric':G.tolist(),'eigenvalues':ev.tolist(),'eigenvectors_columns':V.tolist(),
             'condition_number':float(ev[-1]/ev[0]),'rank':int(np.linalg.matrix_rank(G)),
             'local_predicted':float(np.linalg.norm(J@(lin.x-X0))),
             'nonlinear_starts':[{'success':bool(s.success),'nit':int(s.nit),'error':float(np.sqrt(s.fun/50)),'det':float(det(s.x))} for s in sols],
             'methods':{}}
        for method,x in [('frobenius',xf),('fixed_SQ_prior',xprior),('local_grip',lin.x),('nonlinear_grip',sol.x)]:
            rec['methods'][method]=result(x,chs)
            data[name+'_'+method+'_covariance']=cov(x)
            for ch in CHANNELS:data[name+'_'+method+'_'+ch]=m.forward(x,ch)[0]
        _,jp=m.evaluate(sol.x,chs)
        rec['metric_at_nonlinear']= (jp.T@jp).tolist()
        report['fits'][name]=rec;data['G_'+name]=G
        (OUT/'grip_collini.json').write_text(json.dumps(report,indent=2)+'\n')
        np.savez_compressed(OUT/'grip_collini.npz',**data)
        print('result',name,'eigenvalues',ev,'objectives',{k:v['objective'] for k,v in rec['methods'].items()},'x',sol.x,flush=True)
    print('done',m.count,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=3);p.add_argument('--dt',type=float,default=1.5);p.add_argument('--scan-step',type=float,default=3);p.add_argument('--grid',type=int,default=91);a=p.parse_args();main(a.n,a.dt,a.scan_step,a.grid)
