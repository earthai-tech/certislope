"""Mass-conservative mixed Richards FE march on the actual pit polygon.

Linear triangles, element conductivity, lumped nonlinear storage, active-set
atmospheric boundary, geometry-integrated drains/pumping, adaptive backward Euler.
"""
from __future__ import annotations
import time
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
from scipy.special import hyp2f1
from pit_model import MAT,surface
from pit_devices_v3 import device_weights
RELAX_AFTER=25      # Newton iterations before the stagnation acceptance is allowed
MAX_NEWTON=300      # fail fast; march() then halves the step
PUMP_PSI_ON=1.0     # m: pressure head at the screen where delivery is 50%
PUMP_PSI_WIDTH=0.5  # m: taper width (smooth, so Newton keeps quadratic convergence)


def constitutive(psi,h):
    psi=np.asarray(psi);h=np.asarray(h)
    a=MAT["alpha"][h];n=MAT["n"][h];m=1-1/n
    suction=np.maximum(-psi,0.);v=(a*suction)**n
    se=(1+v)**(-m)
    derivative=m*n*a**n*np.maximum(suction,1e-30)**(n-1)*(1+v)**(-m-1)
    derivative=np.where(psi<0,derivative,0.)
    theta=MAT["tr"][h]+(MAT["ts"][h]-MAT["tr"][h])*se
    # Exact primitive of Se adds compressibility without a nonconservative C*delta.
    primitive=np.where(psi<0,-suction*hyp2f1(1/n,m,1+1/n,-v),psi)
    storage=theta+1e-5*primitive
    cap=(MAT["ts"][h]-MAT["tr"][h])*derivative+1e-5*se
    kr=np.sqrt(se)*(1-np.maximum(1-se**(1/m),0.)**m)**2
    return storage,cap,kr,theta,se


class RichardsPit:
    def __init__(self,mesh,ks,L=0.,q=0.,heads=(-5.,35.)):
        self.mesh=mesh;self.ks=np.asarray(ks);self.tri=mesh["tri"];self.h=mesh["material"]
        self.nnode=len(mesh["nodes"]);self.z=mesh["nodes"][:,1];self.x=mesh["nodes"][:,0]
        self.weights=mesh["area"][:,None]/3
        self.local=np.einsum('eia,eja->eij',mesh["grad"],mesh["grad"])*mesh["area"][:,None,None]
        self.rows=np.repeat(self.tri,3,axis=1).ravel();self.cols=np.tile(self.tri,(1,3)).ravel()
        xl,xr,_=mesh["bounds"]
        left=np.isclose(self.x,xl);right=np.isclose(self.x,xr)
        self.lateral=left|right;self.dirhead=np.where(left,heads[0],heads[1])
        self.surface=np.zeros(self.nnode,dtype=bool);self.surface[np.unique(mesh["top_edges"])]=True
        self.surface&=~self.lateral
        self.rain_weights=np.zeros(self.nnode)
        for a,b in mesh["top_edges"]:
            self.rain_weights[[a,b]]+=abs(self.x[b]-self.x[a])/2
        self.pump,self.drain=device_weights(mesh,L,q)
        self.dref=self.z.copy()  # drain discharges where pore pressure is positive (head above drain elevation)
        self.q=q

    def matrix(self,head):
        psi=head-self.z;kr=constitutive(psi[self.tri].mean(axis=1),self.h)[2]
        return coo_matrix(((self.local*(self.ks*kr)[:,None,None]).ravel(),(self.rows,self.cols)),
                          shape=(self.nnode,self.nnode)).tocsr()

    def storage(self,head):
        values,capacity,*_=constitutive((head-self.z)[self.tri],self.h[:,None])
        stored=np.bincount(self.tri.ravel(),weights=(values*self.weights).ravel(),minlength=self.nnode)
        cap=np.bincount(self.tri.ravel(),weights=(capacity*self.weights).ravel(),minlength=self.nnode)
        return stored,cap

    def conductivity_tangent(self,head):
        p=(head-self.z)[self.tri].mean(axis=1);epsilon=1e-4
        slope=(constitutive(p+epsilon,self.h)[2]-constitutive(p-epsilon,self.h)[2])/(2*epsilon)
        reaction=np.einsum('eij,ej->ei',self.local,head[self.tri])*(self.ks*slope)[:,None]
        blocks=np.broadcast_to(reaction[:,:,None]/3,self.local.shape)
        return coo_matrix((blocks.ravel(),(self.rows,self.cols)),shape=(self.nnode,self.nnode)).tocsr()

    def extraction(self,head):
        """Head-limited well: the requested rate is delivered while the screen is
        saturated and tapers smoothly to zero as pressure head falls below
        PUMP_PSI_ON (a pump cannot lift water from an unsaturated screen).
        Returns nodal extraction and its derivative with respect to head."""
        if not self.pump.any():return np.zeros_like(head),np.zeros_like(head)
        x=(head-self.z-PUMP_PSI_ON)/PUMP_PSI_WIDTH;t=np.tanh(x)
        return self.pump*.5*(1+t),self.pump*.5*(1-t*t)/PUMP_PSI_WIDTH

    def step(self,old,dt,rain):
        initial,_=self.storage(old);guess=old.copy();active=self.surface&((guess-self.z)>-1e-8)
        source=rain*self.rain_weights
        stable_set_iterations=0;damping=.7;previous_change=np.inf
        for iteration in range(1,MAX_NEWTON+1):
            fixed=self.lateral|active;free=~fixed
            prescribed=np.where(active,self.z,self.dirhead)
            # A changed atmospheric set defines a new constrained residual.
            # Enforce it before computing the Newton baseline and line search.
            guess[fixed]=prescribed[fixed]
            stored,cap=self.storage(guess);K=self.matrix(guess)
            sink=self.drain*(guess>self.dref)
            pq,dpq=self.extraction(guess)
            A=K+diags(cap/dt+sink+dpq)+self.conductivity_tangent(guess)
            current_residual=(stored-initial)/dt+K@guess+self.drain*np.maximum(guess-self.dref,0)+pq-source
            increment=np.zeros_like(guess);increment[fixed]=prescribed[fixed]-guess[fixed]
            increment[free]=spsolve(A[free][:,free],-current_residual[free]-A[free][:,fixed]@increment[fixed])
            if not np.isfinite(increment).all():raise RuntimeError("Nonfinite Richards Newton increment")
            baseline=np.linalg.norm(current_residual[free]);alpha=1.
            for backtrack in range(20):
                candidate=guess+alpha*increment;candidate[fixed]=prescribed[fixed]
                if min(candidate-self.z)<-500.:
                    alpha*=.5;continue
                checkS,_=self.storage(candidate)
                checkR=(checkS-initial)/dt+self.matrix(candidate)@candidate+self.drain*np.maximum(candidate-self.dref,0)+self.extraction(candidate)[0]-source
                if np.linalg.norm(checkR[free])<=baseline*(1-1e-4*alpha)+1e-13:break
                alpha*=.5
            else:
                # Residual already at round-off (strict tolerance is max|r|<1e-10): no further
                # decrease is possible, so take the full Newton step instead of failing (counted).
                if max(abs(current_residual[free]),default=0)<1e-10:
                    alpha=1.;candidate=guess+increment;candidate[fixed]=prescribed[fixed];self.floor_steps=getattr(self,"floor_steps",0)+1
                else:raise RuntimeError(f"Richards residual line search failed: dt={dt:g}, residual_norm={baseline:g}, trial_norm={np.linalg.norm(checkR[free]):g}, min_pressure={min(guess-self.z):g}, active={sum(active)}")
            S,_=self.storage(candidate);KC=self.matrix(candidate)
            drain=self.drain*np.maximum(candidate-self.dref,0.)
            pumped=self.extraction(candidate)[0]
            residual=(S-initial)/dt+KC@candidate+drain+pumped-source
            change=float(np.max(abs(candidate-guess)))
            maxres=max(abs(residual[free]),default=0);volume=abs(sum(residual[free]))*dt
            nonlinear_done=change<1e-6 and maxres<1e-10 and volume<1e-6
            # Inexact-Jacobian Newton can stagnate a little above the strict tolerance on
            # long steps with a head-limited well; accept such a converged-in-head state
            # when the unbalanced flux is <0.1% of the step's throughput (flagged), instead of
            # hundreds of futile iterations; the event water-balance residual is still reported.
            scale=float(sum(rain*self.rain_weights))+float(sum(self.pump))+float(sum(abs(residual[self.lateral])))
            relaxed=(not nonlinear_done) and iteration>=RELAX_AFTER and change<1e-6 and maxres<1e-8 and abs(sum(residual[free]))<1e-3*scale
            nonlinear_done=nonlinear_done or relaxed
            # Equilibrate a fixed atmospheric set before changing it. Updating it
            # on every damped Picard iterate caused false release/activation cycles.
            add=self.surface&~active&((candidate-self.z)>1e-7) if nonlinear_done else np.zeros_like(active)
            release=active&(residual>1e-9) if nonlinear_done else np.zeros_like(active)
            new_active=(active|add)&~release
            stable=np.array_equal(new_active,active)
            if change>previous_change*1.2:damping=max(.15,damping*.7)
            previous_change=change;guess=candidate;active=new_active
            if nonlinear_done and not stable:
                stable_set_iterations+=1;previous_change=np.inf;damping=.7
                if stable_set_iterations>25:raise RuntimeError("Atmospheric active set did not stabilize")
            if stable and nonlinear_done:
                lateral_in=float(sum(residual[self.lateral]))
                runoff=-float(sum(residual[active]))
                if runoff < -1e-8:raise RuntimeError("Atmospheric active set injects unprescribed water")
                increment=float(sum(S-initial))
                qdrain=float(sum(drain));qrain=float(sum(rain*self.rain_weights));qpump=float(sum(pumped))
                expected=dt*(qrain+lateral_in-max(runoff,0.)-qdrain-qpump)
                return guess,dict(iterations=iteration,dt_s=dt,storage_change_m2=increment,
                    rain_m2_s=qrain,lateral_in_m2_s=lateral_in,runoff_m2_s=max(runoff,0.),
                    drain_m2_s=qdrain,pump_m2_s=qpump,balance_residual_m2=increment-expected,
                    pump_requested_m2_s=float(sum(self.pump)),
                    relaxed_tolerance=bool(relaxed),
                    max_free_residual_m2_s=float(max(abs(residual[free]),default=0)))
        raise RuntimeError(f"Richards nonconvergence: iterations={iteration}, dt={dt:g}, head_increment={change:g}, max_free_residual={max(abs(residual[free]),default=0):g}, set_updates={stable_set_iterations}")

    def march(self,old,duration,forcing,save_times,dtmax,dt0=900.,dtmin=15.):
        t=0.;head=old.copy();dt=min(dt0,dtmax);history=[];snapshots={0.:head.copy()}
        events=sorted({float(v) for v in save_times if 0<v<=duration}|{float(duration)})
        rejected=0;tick=time.perf_counter()
        while t<duration-1e-6:
            target=min(v for v in events if v>t+1e-6)
            trial=min(dt,target-t,duration-t)
            try:new,diagnostic=self.step(head,trial,float(forcing(t+trial)))
            except RuntimeError as error:
                rejected+=1;dt=trial/2
                if dt<dtmin:raise RuntimeError(f"At hydraulic time {t:g} s: {error}") from error
                continue
            head=new;t+=trial;diagnostic["time_s"]=t;history.append(diagnostic)
            if abs(t-target)<1e-5:snapshots[float(target)]=head.copy()
            if diagnostic["iterations"]<30:dt=min(trial*1.4,dtmax)
            elif diagnostic["iterations"]>90:dt=max(trial*.7,dtmin)
            else:dt=min(max(trial,dt),dtmax)
        return head,snapshots,dict(steps=history,rejected_steps=rejected,runtime_s=time.perf_counter()-tick)

    def initial(self):
        return np.minimum(-5+40*(self.x+120)/420,surface(self.x,self.mesh["beta"]))


def rainfall(P,D,alpha):
    depth=P/1000.;duration=D*3600.
    def intensity(t):
        if t<0 or t>duration:return 0.
        if t<=alpha*duration:return 2*depth*t/(alpha*duration**2)
        return 2*depth*(duration-t)/((1-alpha)*duration**2)
    return intensity


def hydraulic_checks(mesh):
    from pit_model import horizon
    p=np.linspace(-100,20,100);h=np.tile(np.arange(4),25)
    eps=1e-5
    st,cap,*_=constitutive(p,h)
    numeric=(constitutive(p+eps,h)[0]-constitutive(p-eps,h)[0])/(2*eps)
    np.testing.assert_allclose(cap,numeric,rtol=2e-4,atol=1e-9)
    model=RichardsPit(mesh,np.ones(len(mesh["tri"]))*1e-6,heads=(-65.,-65.))
    old=np.full(model.nnode,-65.);new,diag=model.step(old,3600.,0.)
    np.testing.assert_allclose(new,old,rtol=0,atol=2e-8)
    assert abs(diag["balance_residual_m2"])<1e-6
    pump,drain=device_weights(mesh,30.,5e-5)
    np.testing.assert_allclose(pump.sum(),5e-5,rtol=1e-12)
    np.testing.assert_allclose(drain.sum(),2e-7*.5*30,rtol=1e-6)
    patch=100.+.1*mesh["nodes"][:,0]+.2*mesh["nodes"][:,1]
    matrix=model.matrix(patch)
    interior=np.ones(len(patch),dtype=bool);interior[np.unique(mesh["boundary_edges"])]=False
    patch_residual=float(max(abs((matrix@patch)[interior]),default=0))
    assert patch_residual<1e-12
    return dict(storage_derivative="passed",hydrostatic_preservation="passed",device_integrals="passed",
                saturated_linear_head_patch="passed",patch_max_residual_m2_s=patch_residual,
                hydrostatic_max_head_error_m=float(max(abs(new-old))))
