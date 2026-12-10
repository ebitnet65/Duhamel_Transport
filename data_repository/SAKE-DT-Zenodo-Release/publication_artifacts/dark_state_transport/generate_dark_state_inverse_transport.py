#!/usr/bin/env python3
"""Inverse Duhamel transport with an explicit dark terminal-sink control.

The candidate is the full five-state trace-preserving dimer+sink model with
kd=0 at the reference. It is transported toward saved exact dark-truth spectra
at nonzero kd, while the dimer controls may also be fitted.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import least_squares

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
import Liouville_autodiff as autodiff
import Liouville_transport_general as general
from dimer_spectral_observable import DimerSpectrumConfig
from dimer_structural_discrimination import build_structural_observable
from fit_v_system_transport_signal import duhamel_transport_expansion_2d, pathway_state_grid_matrix

jax.config.update("jax_enable_x64",True)

Q0=np.asarray([.025,.014,.022,0.],float)
SCALES=np.asarray([.05,.015,.025,1.],float)
NAMES=("J_12","k_12","gamma_phi","k_d")
FIXED={"omega_1":1.,"omega_2":1.18,"anharmonicity":-.06,
       "gamma_1":.03,"gamma_2":.004,"beta_12":2.5,
       "mu_1":1.,"mu_2":1.,"mu_esa_scale":1.}


def _op(i,j,n=5):
    out=np.zeros((n,n),complex); out[i,j]=1.
    return out


def _build_model(center):
    center=np.asarray(center,float)
    reference={**FIXED,"J_12":center[0],"k_12":center[1],
               "gamma_phi":center[2],"k_d":center[3]}
    pmap=general.ParameterMap(reference_params=reference,controls=tuple(
        general.ControlSpec(name,float(value),float(scale))
        for name,value,scale in zip(NAMES,center,SCALES,strict=True)))
    def ham(p):
        p1,p2,p3=(_op(i,i) for i in (1,2,3))
        return (p["omega_1"]*p1+p["omega_2"]*p2
                +(p["omega_1"]+p["omega_2"]+p["anharmonicity"])*p3
                +p["J_12"]*(_op(1,2)+_op(2,1)))
    def collapses(p):
        out=[np.sqrt(p["gamma_1"])*_op(0,1),np.sqrt(p["gamma_1"])*_op(2,3),
             np.sqrt(p["gamma_2"])*_op(0,2),np.sqrt(p["gamma_2"])*_op(1,3)]
        delta=p["omega_2"]-p["omega_1"]
        out.extend([np.sqrt(p["k_12"]*np.exp(-.5*p["beta_12"]*delta))*_op(2,1),
                    np.sqrt(p["k_12"]*np.exp(+.5*p["beta_12"]*delta))*_op(1,2)])
        out.append(np.sqrt(p["gamma_phi"])*np.diag([-2.,0.,0.,2.,0.]))
        out.append(np.sqrt(p["k_d"])*_op(4,1))
        return out
    def mu_plus(p):
        return (p["mu_1"]*_op(1,0)+p["mu_2"]*_op(2,0)
                +p["mu_esa_scale"]*p["mu_2"]*_op(3,1)
                +p["mu_esa_scale"]*p["mu_1"]*_op(3,2))
    model=general.LiouvilleModel.from_hamiltonian(
        dimension=5,hamiltonian=ham,collapse_ops=collapses,
        initial_state=lambda _p:general.vec(_op(0,0)),
        transition_dipole=lambda p:mu_plus(p)+mu_plus(p).conj().T,
        dipole_components=lambda p:(mu_plus(p),mu_plus(p).conj().T))
    return model,pmap


def _jax_generator(center):
    center=jnp.asarray(center,dtype=jnp.float64)
    eye=jnp.eye(5,dtype=jnp.complex128)
    def op(i,j): return jnp.zeros((5,5),dtype=jnp.complex128).at[i,j].set(1.)
    def diss(c):
        cdc=c.conj().T@c
        return jnp.kron(c.conj(),c)-.5*jnp.kron(eye,cdc)-.5*jnp.kron(cdc.T,eye)
    def from_lambda(lam):
        j,k,g,kd=center+jnp.asarray(SCALES)*lam
        p1,p2,p3=op(1,1),op(2,2),op(3,3)
        h=(FIXED["omega_1"]*p1+FIXED["omega_2"]*p2
           +(FIXED["omega_1"]+FIXED["omega_2"]+FIXED["anharmonicity"])*p3
           +j*(op(1,2)+op(2,1)))
        l=-1j*(jnp.kron(eye,h)-jnp.kron(h.T,eye))
        l=l+FIXED["gamma_1"]*(diss(op(0,1))+diss(op(2,3)))
        l=l+FIXED["gamma_2"]*(diss(op(0,2))+diss(op(1,3)))
        delta=FIXED["omega_2"]-FIXED["omega_1"]
        l=l+k*jnp.exp(-.5*FIXED["beta_12"]*delta)*diss(op(2,1))
        l=l+k*jnp.exp(+.5*FIXED["beta_12"]*delta)*diss(op(1,2))
        z=jnp.diag(jnp.asarray([-2.,0.,0.,2.,0.],dtype=jnp.complex128))
        l=l+g*diss(z)
        # Rate-linear Lindblad form is regular at kd=0; the exact model uses
        # sqrt(kd)|d><e1| as its collapse operator.
        return l+kd*diss(op(4,1))
    return from_lambda


def _cached_signal_grid(model,pmap,lam,w1,w3,pathways,*,tau2,eta):
    params=pmap.params(lam); L=model.L(params); rho=model.rho0(params)
    mu=model.mu(params); components=model.mu_components(params); u2=model.U(L,tau2)
    signs={s:general.omega1_sign_for_sector(s) for s in ("RP","NRP")}
    g1={s:[model.G(L,signs[s]*float(w),eta) for w in w1] for s in signs}
    g3=[model.G(L,-float(w),eta) for w in w3]
    out=np.empty((len(w1)*len(w3),len(pathways)),complex)
    for col,item in enumerate(pathways):
        j1=general.interaction_super(*item.pathway[0],mu=mu,dipole_components=components)
        j2=general.interaction_super(*item.pathway[1],mu=mu,dipole_components=components)
        j3=general.interaction_super(*item.pathway[2],mu=mu,dipole_components=components)
        z=np.empty((len(w3),len(w1)),complex)
        for i3,r3 in enumerate(g3):
            for i1,r1 in enumerate(g1[item.sector]):
                state=r3@j3@u2@j2@r1@j1@rho
                z[i3,i1]=np.trace(mu@general.mat(state,model.dimension))
        out[:,col]=z.reshape(-1)
    return out


def _pack(z):
    z=np.asarray(z).ravel(); return np.r_[z.real,z.imag]


def _terms(exp,lam):
    t0=exp.evaluate(lam,order=0); t1=exp.evaluate(lam,order=1)-t0
    t2=exp.evaluate(lam,order=2)-exp.evaluate(lam,order=1)
    t3=exp.evaluate(lam,order=3)-exp.evaluate(lam,order=2)
    return [t0,t1,t2,t3]


def _orth_basis(p,rtol=1e-10):
    u,s,_=np.linalg.svd(p,full_matrices=False)
    rank=int(np.sum(s>s[0]*rtol)) if len(s) and s[0]>0 else 0
    return u[:,:rank],s,rank


def _path_change(model0,pmap0,model1,pmap1,projection_grid,pathways,t,eta):
    p0=pathway_state_grid_matrix(model0,pmap0,pmap0.zero(),projection_grid,projection_grid,
                                 pathways,tau2=t,eta=eta)
    p1=pathway_state_grid_matrix(model1,pmap1,pmap1.zero(),projection_grid,projection_grid,
                                 pathways,tau2=t,eta=eta)
    q0,s0,r0=_orth_basis(p0); q1,s1,r1=_orth_basis(p1)
    overlap=q0.conj().T@q1
    sv=np.linalg.svd(overlap,compute_uv=False) if overlap.size else np.asarray([])
    projection_res=np.linalg.norm(p1-q0@(q0.conj().T@p1))/max(np.linalg.norm(p1),1e-30)
    col_ov=[]
    for a,b in zip(p0.T,p1.T,strict=True):
        col_ov.append(float(abs(np.vdot(a,b))/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30)))
    return {"reference_rank":r0,"target_rank":r1,
            "reference_singular_values":s0.tolist(),"target_singular_values":s1.tolist(),
            "principal_angle_cosines":sv.tolist(),
            "principal_angles_degrees":np.degrees(np.arccos(np.clip(sv,0,1))).tolist(),
            "relative_projection_residual":float(projection_res),
            "same_label_normalized_overlaps":col_ov}


def run_case(kd:float,baseline:Path,out:Path,nfreq=21,projection_nfreq=5,
             waits=(.2,1.,4.),n_quad=2,order=3,steps=(1,2,4)):
    t0=time.perf_counter(); out.mkdir(parents=True,exist_ok=True)
    truth_dir=Path("publication_artifacts/dark_state_transport/trap_sweep")/f"kd_{kd:g}"
    truth_npz=np.load(truth_dir/"dark_state_transport_comparison.npz")
    truth_meta=json.loads((truth_dir/"dark_state_transport_comparison.json").read_text())
    grid=np.asarray(truth_npz["omega_grid"],float)
    times=np.asarray(truth_npz["waiting_times"],float)
    targets=np.asarray(truth_npz["truth_spectra"],complex)
    projection_grid=np.linspace(grid[0],grid[-1],projection_nfreq)
    model,pmap=_build_model(Q0)
    derivatives=autodiff.jax_liouvillian_derivatives_from_lambda(
        _jax_generator(Q0),control_dimension=4,liouville_dimension=25,max_order=3)
    paths=general.canonical_pathways(("RP","NRP"))
    candidates={}; weights={}; expansions={}; basis_meta={}; pathway_meta={}
    for ti,t in enumerate(times):
        joined=[]; selected_by_sector=[]; expansion_by_sector=[]; path_info=[]
        for sector in ("RP","NRP"):
            sector_paths=[p for p in paths if p.sector==sector]
            selected,residuals=general.independent_canonical_pathways(
                model,pmap,projection_grid,sector_paths,stage="after_G3",tau2=float(t),eta=.035,rtol=1e-10)
            ref_signal=_cached_signal_grid(model,pmap,pmap.zero(),grid,grid,selected,tau2=float(t),eta=.035)
            exp=duhamel_transport_expansion_2d(
                model,pmap,projection_grid,projection_grid,selected,
                liouvillian_derivatives=derivatives,tau2=float(t),eta=.035,
                n_quad=n_quad,max_order=3,rcond=1e-11)
            joined.append(ref_signal); selected_by_sector.append(selected); expansion_by_sector.append(exp)
            path_info.append({"sector":sector,"canonical_pathways":len(sector_paths),
                              "retained_pathways":len(selected),
                              "max_unselected_residual":float(max(
                                  [float(r) for p,r in zip(sector_paths,residuals,strict=True)
                                   if p.label not in {x.label for x in selected}],default=0.))})
        joined=np.column_stack(joined)
        full_ref=np.sum(_cached_signal_grid(model,pmap,pmap.zero(),grid,grid,paths,
                                             tau2=float(t),eta=.035),axis=1)
        w=np.linalg.pinv(joined,rcond=1e-11)@full_ref
        closure=float(np.linalg.norm(joined@w-full_ref)/max(np.linalg.norm(full_ref),1e-30))
        if closure>2e-8: raise RuntimeError(f"reference pathway closure failed at t={t}: {closure:g}")
        # Store sector-specific reference signals/expansions and calibrated weights.
        specs=[]; start=0
        for sig,exp,selected in zip(joined_signals(joined,selected_by_sector),expansion_by_sector,selected_by_sector,strict=True):
            ww=w[start:start+sig.shape[1]]; start+=sig.shape[1]
            specs.append((sig,exp,ww,selected))
        candidates[float(t)]=full_ref.reshape(nfreq,nfreq)
        weights[float(t)]=specs; expansions[float(t)]=specs
        basis_meta[float(t)]={"sectors":path_info,"reference_closure_relative_error":closure}

    # Check that the reference is exactly the saved dimer response and the
    # requested dark truth is exactly the full explicit-sink response.
    base_npz=np.load(baseline/"dark_state_transport_comparison.npz")
    reference_err=float(np.linalg.norm(np.asarray([candidates[float(t)] for t in times])-
                                      base_npz["reference_pathway_spectra"].reshape(len(times),nfreq,nfreq))
                        /max(np.linalg.norm(base_npz["reference_pathway_spectra"]),1e-30))
    truth_check=[]
    qtarget=Q0.copy(); qtarget[3]=kd
    target_model,target_map=_build_model(qtarget)
    for t,target in zip(times,targets,strict=True):
        direct=np.sum(_cached_signal_grid(target_model,target_map,target_map.zero(),grid,grid,paths,
                                           tau2=float(t),eta=.035),axis=1).reshape(nfreq,nfreq)
        truth_check.append(float(np.linalg.norm(direct-target)/max(np.linalg.norm(target),1e-30)))

    lo=np.asarray([(-.1-Q0[0])/SCALES[0],(1e-5-Q0[1])/SCALES[1],
                   (1e-5-Q0[2])/SCALES[2],0.])
    hi=np.asarray([(.1-Q0[0])/SCALES[0],(.03-Q0[1])/SCALES[1],
                   (.04-Q0[2])/SCALES[2],1.5])
    lo=np.maximum(lo,-.8); hi=np.minimum(hi,.8) # preserve prior dimer fit box
    hi[3]=1.5
    def predict(lam,selected_times):
        result={}
        for t in selected_times:
            total=np.zeros(nfreq*nfreq,complex)
            for sig,exp,w,_selected in weights[float(t)]:
                total+=sig@(exp.evaluate(lam,order=order).T@w)
            result[float(t)]=total.reshape(nfreq,nfreq)
        return result
    def residual(lam,selected_times):
        return np.concatenate([_pack(predict(lam,selected_times)[float(t)]-
                                     targets[np.where(times==float(t))[0][0]]) for t in selected_times])
    fit_results={}
    for t in times:
        fit=least_squares(lambda x:residual(x,[float(t)]),np.zeros(4),bounds=(lo,hi),jac="3-point",
                          xtol=2e-9,ftol=2e-9,gtol=2e-9,max_nfev=160)
        fit_results[str(float(t))]={"lambda":fit.x.tolist(),"parameters":(Q0+SCALES*fit.x).tolist(),
            "cost":float(np.dot(fit.fun,fit.fun)),"success":bool(fit.success),"nfev":int(fit.nfev),
            "njev":int(fit.njev) if fit.njev is not None else None,"optimality":float(fit.optimality),
            "relative_complex_l2":float(np.linalg.norm(predict(fit.x,[float(t)])[float(t)]-
                targets[np.where(times==float(t))[0][0]])/
                max(np.linalg.norm(targets[np.where(times==float(t))[0][0]]),1e-30))}
    joint=least_squares(lambda x:residual(x,list(map(float,times))),np.zeros(4),bounds=(lo,hi),jac="3-point",
                        xtol=2e-9,ftol=2e-9,gtol=2e-9,max_nfev=200)
    joint_lam=joint.x; joint_q=Q0+SCALES*joint_lam
    joint_pred=predict(joint_lam,list(map(float,times)))
    joint_err=[float(np.linalg.norm(joint_pred[float(t)]-truth)/max(np.linalg.norm(truth),1e-30))
               for t,truth in zip(times,targets,strict=True)]

    # Exact pathway geometry at true kd, with the dimer controls held at truth.
    exact_pathway={}; true_lambda=np.asarray([0.,0.,0.,kd/SCALES[3]])
    for t in times:
        per_sector={}
        for sector in ("RP","NRP"):
            selected=next(spec[3] for spec in weights[float(t)] if spec[3][0].sector==sector)
            ref_model,ref_map=_build_model(Q0)
            tgt_model,tgt_map=_build_model(qtarget)
            per_sector[sector]=_path_change(ref_model,ref_map,tgt_model,tgt_map,
                                             projection_grid,selected,float(t),.035)
        exact_pathway[str(float(t))]=per_sector

    # Straight physical path q(s)=q0+s*(0,0,0,kd). For t2=1, compose local
    # order-3 Duhamel maps and report reconstruction error versus exact truth.
    path_step_results={}
    representative=float(times[np.argmin(np.abs(times-1.0))])
    for nsteps in (1,2,4):
        by_sector={}; total_spectrum=np.zeros(nfreq*nfreq,complex)
        for spec in weights[representative]:
            sig,base_exp,w,selected=spec
            accumulated=np.eye(len(selected),dtype=complex)
            step_norms=[]
            for i in range(nsteps):
                center=Q0.copy(); center[3]=kd*i/nsteps
                mdl,mpm=_build_model(center)
                local_derivatives=dict(derivatives)
                local_derivatives[()] = np.asarray(mdl.L(mpm.params(mpm.zero())))
                local=duhamel_transport_expansion_2d(
                    mdl,mpm,projection_grid,projection_grid,selected,
                    liouvillian_derivatives=local_derivatives,tau2=representative,eta=.035,
                    n_quad=n_quad,max_order=3,rcond=1e-11)
                delta=np.asarray([0.,0.,0.,kd/(nsteps*SCALES[3])])
                tt=local.evaluate(delta,order=order)
                accumulated=tt@accumulated
                step_norms.append(float(np.linalg.norm(tt-np.eye(len(selected)),'fro')))
            total_spectrum+=sig@(accumulated.T@w)
            by_sector[spec[3][0].sector]={"cumulative_transport_matrix_real":accumulated.real.tolist(),
                                           "cumulative_transport_matrix_imag":accumulated.imag.tolist(),
                                           "per_step_frobenius_changes":step_norms}
        err=float(np.linalg.norm(total_spectrum.reshape(nfreq,nfreq)-targets[np.where(times==representative)[0][0]])
                  /max(np.linalg.norm(targets[np.where(times==representative)[0][0]]),1e-30))
        path_step_results[str(nsteps)]={"waiting_time":representative,"sector_transports":by_sector,
                                         "relative_complex_l2_to_truth":err}

    # Duhamel order contributions and exact coordinate endpoint for the truth
    # direction, per t2 and sector, expose how pathway mixing changes with kd.
    order_terms={}
    for t in times:
        order_terms[str(float(t))]={}
        for sig,exp,w,selected in weights[float(t)]:
            lam=true_lambda; parts=_terms(exp,lam)
            endpoint=exp.evaluate(lam,order=order)
            norms=[float(np.linalg.norm(x,'fro')) for x in parts]
            order_terms[str(float(t))][selected[0].sector]={
                "T_order_frobenius_norms":norms,
                "relative_change_from_reference":float(np.linalg.norm(endpoint-exp.T0,'fro')/
                    max(np.linalg.norm(exp.T0,'fro'),1e-30)),
                "calibrated_signal_weight_l2":float(np.linalg.norm(w))}

    metadata={"reference":{"parameters":Q0.tolist(),"kd":0.0},
      "target_kd":float(kd),"target_truth_parameters":truth_meta["truth_parameters"],
      "control_names":list(NAMES),"control_scales":SCALES.tolist(),
      "grid":{"nfreq":nfreq,"projection_nfreq":projection_nfreq,"omega_min":float(grid[0]),
              "omega_max":float(grid[-1]),"eta":.035},
      "waiting_times":times.tolist(),"duhamel_order":order,"n_quad":n_quad,
      "parameter_bounds_scaled":{"lambda_J_k_g":[-.8,.8],"lambda_kd":[0.,1.5]},
      "reference_vs_saved_dimer_relative_error":reference_err,
      "exact_full_sink_vs_saved_truth_relative_error_by_t2":truth_check,
      "joint_fit":{"lambda":joint_lam.tolist(),"parameters":joint_q.tolist(),
          "cost":float(np.dot(joint.fun,joint.fun)),"success":bool(joint.success),
          "nfev":int(joint.nfev),"njev":int(joint.njev) if joint.njev is not None else None,
          "optimality":float(joint.optimality),"relative_complex_l2_by_t2":joint_err},
      "independent_fits":fit_results,"basis_and_closure":basis_meta,
      "exact_pathway_subspace_change_at_true_kd":exact_pathway,
      "straight_path_step_convergence_at_t2_near_1":path_step_results,
      "one_step_duhamel_order_diagnostics_at_true_kd":order_terms,
      "optimizer_runtime_seconds":float(time.perf_counter()-t0),
      "interpretation":"Noiseless exact-model inversion: recovered kd is parameter identifiability under this grid and transport approximation, not a noise-aware detection threshold."}
    # JSON has no complex-number type. Serialize pathway transport matrices as
    # separate real and imaginary arrays.
    metadata_json=json.dumps(metadata,indent=2,allow_nan=False)+"\n"
    json_path=out/"inverse_dark_state_transport.json"
    json_tmp=json_path.with_suffix(".json.tmp")
    json_tmp.write_text(metadata_json)
    json_tmp.replace(json_path)
    np.savez_compressed(out/"inverse_dark_state_transport.npz",omega_grid=grid,waiting_times=times,
        reference_parameters=Q0,target_kd=np.asarray(kd),joint_fit_parameters=joint_q,
        joint_fit_lambda=joint_lam,truth_spectra=targets,
        joint_transported_spectra=np.asarray([joint_pred[float(t)] for t in times]),
        joint_residual_spectra=np.asarray([joint_pred[float(t)]-y for t,y in zip(times,targets,strict=True)]),
        per_time_fit_parameters=np.asarray([fit_results[str(float(t))]["parameters"] for t in times]),
        truth_direction_lambda=true_lambda)
    print(json.dumps({"kd":kd,"joint_parameters":joint_q.tolist(),"joint_relative_l2":joint_err,
                      "joint_nfev":int(joint.nfev),"per_time_parameters":
                          {t:v["parameters"] for t,v in fit_results.items()},
                      "path_step_errors":{n:v["relative_complex_l2_to_truth"] for n,v in path_step_results.items()},
                      "runtime_seconds":metadata["optimizer_runtime_seconds"]},indent=2))


def joined_signals(joined,selected_by_sector):
    result=[]; start=0
    for selected in selected_by_sector:
        n=len(selected); result.append(joined[:,start:start+n]); start+=n
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kd",type=float,required=True)
    p.add_argument("--baseline-dir",type=Path,default=Path("publication_artifacts/dark_state_transport"))
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--nfreq",type=int,default=21)
    p.add_argument("--projection-nfreq",type=int,default=5)
    p.add_argument("--n-quad",type=int,default=2)
    p.add_argument("--order",type=int,choices=(1,2,3),default=3)
    a=p.parse_args()
    if a.kd<=0: p.error("target kd must be positive")
    run_case(a.kd,a.baseline_dir,a.output_dir,a.nfreq,a.projection_nfreq,n_quad=a.n_quad,order=a.order)


if __name__=="__main__": main()
