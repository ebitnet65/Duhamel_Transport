"""Collini finite-pulse DQC direct comparison and held-out R/NR-only repair.

Run adjacent to reproduce_collini.py and grip_collini.py from archived
Duhamel_Transport commit a7bc780e47232cef65ffd761334504fd9d5fd4a3, or pass
--source-dir. No measured spectra or calibrated noise covariance.
"""
from pathlib import Path
import argparse, json, sys
import numpy as np

def plot(data,filename,refined=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    z0=data["reported_DQC"].real
    peak=np.abs(z0).max()
    diffs=[(data[k+"_DQC"].real-z0)/peak*100 for k in ("joint_repair","sq_only_repair")]
    dpeak=max(np.max(np.abs(d)) for d in diffs)
    fig,axs=plt.subplots(2,3,figsize=(10.4,6.3),layout="constrained")
    for row,(key,title,d) in enumerate(zip(("joint_repair","sq_only_repair"),
                 ("Joint GRIP (R + NR + DQC)","GRIP (R + NR only)"),diffs)):
        for col,(z,h) in enumerate([(z0/peak,"Literature-rate model"),
                                   (data[key+"_DQC"].real/peak,title),
                                   (d,"GRIP − literature")]):
            ax=axs[row,col]
            lim=1 if col<2 else dpeak
            im=ax.contourf(data["omega2"],data["omega3"],z,np.linspace(-lim,lim,41),cmap="RdBu_r",extend="both",zorder=-10)
            ax.set_rasterization_zorder(-1)
            ax.set_title(h,fontsize=11)
            ax.set_xlabel(r"$\omega_2$ (cm$^{-1}$)")
            if col==0:ax.set_ylabel(r"$\omega_3$ (cm$^{-1}$)")
            ax.xaxis.set_major_locator(MaxNLocator(4));ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.tick_params(labelsize=8)
            if row==1 and col in (1,2):
                group=axs[:,:2].ravel().tolist() if col==1 else axs[:,2].ravel().tolist()
                cb=fig.colorbar(im,ax=group,shrink=.85,pad=.015,ticks=np.linspace(-lim,lim,5))
                cb.ax.tick_params(labelsize=8)
                cb.set_label("Relative signal" if col<2 else "% of reference peak",fontsize=8)
            if col==0:
                ax.text(.02,.98,"(a)" if row==0 else "(d)",ha="left",va="top",transform=ax.transAxes,fontsize=10)
            else:
                ax.text(.02,.98,"("+chr(ord("a")+3*row+col)+")",ha="left",va="top",transform=ax.transAxes,fontsize=10)
    fig.suptitle("Collini porphyrin J-aggregate: computed DQC spectra"+(" · refined" if refined else ""),fontsize=14)
    fig.savefig(str(filename)+".pdf",dpi=150);fig.savefig(str(filename)+".png",dpi=180);plt.close(fig)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=Path(__file__).parent)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent/"dqc_comparison")
    parser.add_argument("--refine", action="store_true", help="Evaluate held-fixed candidates with n=4, dt=1 fs, scan step ~2 fs")
    parser.add_argument("--plot-only", action="store_true", help="Regenerate figures from existing spectra.npz / refined_dqc.npz, no recomputation")
    args=parser.parse_args()
    if args.plot_only:
        with np.load(args.out/"spectra.npz") as data: plot(data,args.out/"grip_collini_dqc_comparison")
        if (args.out/"refined_dqc.npz").exists():
            with np.load(args.out/"refined_dqc.npz") as data: plot(data,args.out/"grip_collini_dqc_comparison_refined",True)
        return
    sys.path.insert(0,str(args.source_dir))
    from grip_collini import Forward,cov,coords,frobenius,solve,det,detjac,X0,CHANNELS
    from reproduce_collini import Model,K0,spectrum
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, ScalarFormatter
    args.out.mkdir(exist_ok=True,parents=True)

    # Published development benchmark (archived text rounds to 7 decimals):
    # complete the lower rank-two sheet exactly, retaining a and b as archived.
    a,b=.8142591,.6215983
    x_joint=np.array([a,b,a*b-np.sqrt((1-a*a)*(1-b*b))])
    assert abs(x_joint[2]-.0514142)<2e-6
    assert abs(det(x_joint)) < 1e-12
    x_frob=coords(frobenius(K0))
    f=Forward(n=3,dt=1.5,scan_step=3.,grid=91)
    sq=["R","NR"]
    _,J=f.evaluate(X0,sq); G=J.T@J
    x_lin=solve(lambda x:50*(x-X0)@G@(x-X0),lambda x:100*G@(x-X0),x_frob)
    assert x_lin.success and det(x_lin.x)>-1e-8, x_lin
    def objective(x):
        r,_=f.evaluate(x,sq);return 50*np.dot(r,r)
    def jac(x):
        r,j=f.evaluate(x,sq);return 100*j.T@r
    solns=[]
    for init in (x_lin.x,x_frob):
        sol=solve(objective,jac,init)
        print("SQ fit:",sol.success,sol.nit,sol.x,np.sqrt(sol.fun/50),det(sol.x),flush=True)
        solns.append(sol)
    good=[s for s in solns if s.success and det(s.x)>-1e-8]
    assert len(good)>0,"no successful R/NR-only fit"
    best=min(good,key=lambda s:s.fun)
    x_hold=best.x
    cmap={"reported":X0,"joint_repair":x_joint,"sq_only_repair":x_hold}
    report={"source":{"repo":"ebitnet65/Duhamel_Transport","commit":"a7bc780e47232cef65ffd761334504fd9d5fd4a3",
                      "benchmark":"Bolzonello, Fassioli and Collini, JPCL (2016), 10.1021/acs.jpclett.6b02433",
                      "joint_candidate":"archived nonlinear GRIP joint R/NR/DQC; r13,r1f rounded 7 decimals; r3f completed exactly on PSD boundary"},
            "settings":{"n_per_mode":3,"dt_fs":1.5,"scan_step_approx_fs":3,
                        "grid":91,"DQC_t2_fs":[0,150],"DQC_t1_fs":0,
                        "R_NR_t2_fs":0,"R_NR_t1_fs":[0,75],
                        "field_FWHM_intensity_cm-1":450.,"carrier_cm-1":20420.,"thermal_K":295.,"chain_sites":13,
                        "objective":"equal relative complex L2 per channel, RMS over channels; not calibrated noise",
                        "phase":"same complex commutator convention as archived model; signed real part; no independent phase/intensity alignment"},
            "sq_only_fit":{"local_x":x_lin.x.tolist(),"nonlinear_starts":[{"x":s.x.tolist(),"status":bool(s.success),"iterations":int(s.nit),"message":str(s.message),"relative_RMS":float(np.sqrt(s.fun/50))} for s in solns]},
            "candidate":{},"geometry":{},"validation":{}}
    data={"omega2":f.f1["DQC"],"omega1":f.f1["R"],"omega3":f.f3}
    def calc_stats(ref,z,freq2,freq3):
        peak=np.max(np.abs(ref.real));d=z-ref
        itr=np.unravel_index(np.argmax(z.real),z.shape);itn=np.unravel_index(np.argmin(z.real),z.shape)
        align=np.vdot(z,ref)/np.vdot(z,z)
        return {
            "complex_relative_L2":float(np.linalg.norm(d)/np.linalg.norm(ref)),
            "real_relative_L2":float(np.linalg.norm(d.real)/np.linalg.norm(ref.real)),
            "real_max_abs_difference_over_reference_peak":float(np.abs(d.real).max()/peak),
            "complex_norm_ratio":float(np.linalg.norm(z)/np.linalg.norm(ref)),
            "real_positive_peak_over_reference_peak":float(z.real[itr]/peak),
            "real_negative_peak_over_reference_peak":float(z.real[itn]/peak),
            "positive_peak_center_cm-1":[float(freq2[itr[1]]),float(freq3[itr[0]])],
            "negative_peak_center_cm-1":[float(freq2[itn[1]]),float(freq3[itn[0]])],
            "phase_and_amplitude_aligned_complex_relative_L2":float(np.linalg.norm(align*z-ref)/np.linalg.norm(ref))
        }
    for name,x in cmap.items():
        k=cov(x)
        records={"x":x.tolist(),"K_ps-1":k.tolist(),"eig_K_ps-1":np.linalg.eigvalsh(k).tolist(),
                 "det_correlation":float(det(x)),
                 "R_NR_fit_error":f.err(x,sq),"R_NR_DQC_error":f.err(x,CHANNELS),"metrics":{}}
        for ch in CHANNELS:
            z,j=f.forward(x,ch)
            data[f"{name}_{ch}"]=z;data[f"{name}_{ch}_J"]=j
            records["metrics"][ch]=calc_stats(f.ref[ch],z,f.f1[ch],f.f3)
        report["candidate"][name]=records
        data[f"{name}_K"]=k
        print(name,records["metrics"]["DQC"],flush=True)
        # Independent undifferentiated DQC solver for each candidate.
        s=spectrum(Model(k,3),"DQC",f.scans["DQC"],f.f1["DQC"],f.f3,f.dt,f.sigma,True)
        er=float(np.linalg.norm(s-data[f"{name}_DQC"])/np.linalg.norm(s))
        assert er<1e-10,er
        report["validation"][name+"_DQC_independent_solver_relative_error"]=er

        # Metric uses reference-channel normalized Jacobians with NO map-count
        # factors; independent channel approximation. Means reported separately.
        gs={ch: np.real(jj.conj().T@jj) for ch in CHANNELS
            for jj in [data[f"{name}_{ch}_J"].reshape(-1,3)/f.norm[ch]]}
        gsq=gs["R"]+gs["NR"];gj=gsq+gs["DQC"]
        ev,V=np.linalg.eigh(gsq);evj=np.linalg.eigvalsh(gj)
        def eigproj(g):return np.diag(V.T@g@V)
        def profile(g):return 1/np.diag(np.linalg.inv(g))
        weak=[0,2];stiff=[1]
        def schur(g):return g[np.ix_(weak,weak)]-g[np.ix_(weak,stiff)]@np.linalg.inv(g[np.ix_(stiff,stiff)])@g[np.ix_(stiff,weak)]
        weak_sq=np.linalg.eigvalsh(schur(gsq)); weak_j=np.linalg.eigvalsh(schur(gj))
        record={"eigs_sq_sum":ev.tolist(),"eigs_joint_sum":evj.tolist(),"sq_basis_eigenvectors_columns":V.tolist(),
                "dqc_directional_norms":np.sqrt(np.clip(eigproj(gs["DQC"]),0,None)).tolist(),
                "sq_directional_norms":np.sqrt(ev).tolist(),
                "dqc_added_fraction_vs_sq":(eigproj(gs["DQC"])/ev).tolist(),
                "joint_sum_vs_sq_eigenvalue_ratio":(evj/ev).tolist(),
                "joint_mean_vs_sq_mean_eigenvalue_ratio":(evj/ev*2/3).tolist(),
                "profiled_info_sq_sum":profile(gsq).tolist(),"profiled_info_joint_sum":profile(gj).tolist(),
                "profiled_info_sum_gain":(profile(gj)/profile(gsq)).tolist(),
                "profiled_info_mean_gain":(profile(gj)/profile(gsq)*2/3).tolist(),
                "weak_plane_schur_eigs_sq_sum":weak_sq.tolist(),"weak_plane_schur_eigs_joint_sum":weak_j.tolist(),
                "weak_plane_schur_gain":(weak_j/weak_sq).tolist(),
                "condition_number_sq":float(ev[-1]/ev[0]),"condition_number_joint":float(evj[-1]/evj[0]),
                "channel_metrics":{k:v.tolist() for k,v in gs.items()}}
        report["geometry"][name]=record
        data[name+"_G_SQ"]=gsq;data[name+"_G_DQC"]=gs["DQC"];data[name+"_G_JOINT"]=gj
        print(name,"geometry",record,flush=True)
    # DQC tangent at held-out repair vs independent finite-difference solver.
    for i in range(3):
        delta=1e-4*np.eye(3)[i]; zz=[]
        for sgn in (-1,1):
            m=Model(cov(x_hold+sgn*delta),3)
            zz.append(spectrum(m,"DQC",f.scans["DQC"],f.f1["DQC"],f.f3,f.dt,f.sigma,True))
        num=(zz[1]-zz[0])/2e-4; ana=data["sq_only_repair_DQC_J"][...,i]
        er=float(np.linalg.norm(num-ana)/np.linalg.norm(num))
        report["validation"][f"sq_repair_DQC_tangent_{i}_relative_error"]=er
        assert er<1e-6,er
    # Ordered impulsive DQC exact blind direction check (finite pulse derivative
    # does not vanish because overlapping pulses admit other chronological orders).
    iz=[]
    for sgn in (-1,1):
        iz.append(spectrum(Model(cov(X0+sgn*1e-4*np.eye(3)[0]),3),"DQC",
                          f.scans["DQC"],f.f1["DQC"],f.f3,f.dt,f.sigma,False))
    blind=float(np.linalg.norm(iz[1]-iz[0])/np.linalg.norm(iz[0]))
    report["validation"]["ordered_impulsive_DQC_r13_relative_pair_change"]=blind
    assert blind<1e-12,blind

    plot(data,args.out/"grip_collini_dqc_comparison")
    (args.out/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    np.savez_compressed(args.out/"spectra.npz",**data)
    if args.refine:
        # Reevaluate fixed candidates, not fit on the refined grid. Reference norm
        # is defined anew using same refined grid for both models.
        step=2.;scan=np.linspace(0,150,round(150/step)+1)
        rd={"omega2":data["omega2"],"omega3":data["omega3"]}
        for key,x in cmap.items():
            rd[key+"_DQC"]=spectrum(Model(cov(x),4),"DQC",scan,rd["omega2"],rd["omega3"],1.,f.sigma,True)
        report["refinement"]={"n_per_mode":4,"dt_fs":1.,"scan_step_fs":2.,"fit_reoptimized":False,
                              "stats":{key:calc_stats(rd["reported_DQC"],rd[key+"_DQC"],rd["omega2"],rd["omega3"]) for key in cmap}}
        (args.out/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
        np.savez_compressed(args.out/"refined_dqc.npz",**rd)
        plot(rd,args.out/"grip_collini_dqc_comparison_refined",True)
        print("REFINEMENT",report["refinement"],flush=True)

if __name__=="__main__":main()
