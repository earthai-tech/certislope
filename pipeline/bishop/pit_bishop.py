"""Circular simplified Bishop analysis using the same hydraulic/material fields.

v3 copy of computation/pit_bishop.py: identical except that the
constitutive relations are imported from pit_hydraulics_v3 (the v1 and
v3 functions agree to 0.0 on psi in [-40, 10] m for all horizons,
checked 2026-12-12), because pit_hydraulics.py is not in the v3 run
directory.
"""
import numpy as np
from scipy.interpolate import LinearNDInterpolator,NearestNDInterpolator
from numpy.polynomial.legendre import leggauss
from pit_model import MAT,surface,horizon
from pit_hydraulics_v3 import constitutive


def circles(beta,H=60.,count=8):
    crest=H/np.tan(np.deg2rad(beta));output=[]
    exits=[(x,0.) for x in np.linspace(-.4*H,0,3)]
    exits += [(a*crest,a*H) for a in (.15,.3,.5)]
    entries=[(x,H) for x in np.linspace(crest+.05*H,crest+1.3*H,count)]
    for low in exits:
        for upper in entries:
            p1=np.array(low);p2=np.array(upper);d=p2-p1;normal=np.array([-d[1],d[0]])/np.linalg.norm(d)
            for offset in np.linspace(.6*H,3.*H,count):
                centre=(p1+p2)/2+offset*normal;R=np.linalg.norm(centre-p1)
                if centre[1]<=H:continue
                x=np.linspace(p1[0],p2[0],65)
                if np.any(R**2-(x-centre[0])**2<=0):continue
                z=centre[1]-np.sqrt(R**2-(x-centre[0])**2)
                if np.any(z[1:-1]>=surface(x[1:-1],beta,H)-1e-5):continue
                if min(z)<-55.:continue
                output.append((centre[0],centre[1],R,p1[0],p2[0]))
    return output


def safety(mesh,head,c,phi,n_slices=48,homogeneous=None):
    nodes=mesh["nodes"];psi=head-nodes[:,1]
    interp=LinearNDInterpolator(nodes,psi,fill_value=np.nan)
    ci=NearestNDInterpolator(mesh["centres"],c);pi=NearestNDInterpolator(mesh["centres"],phi)
    quad,weights=leggauss(6);best=np.inf;critical=None
    for xc,zc,R,left,right in circles(mesh["beta"],mesh["H"]):
        edges=np.linspace(left,right,n_slices+1);x=(edges[1:]+edges[:-1])/2;b=np.diff(edges)
        rad=R*R-(x-xc)**2
        if np.any(rad<=0):continue
        bottom=zc-np.sqrt(rad);top=surface(x,mesh["beta"],mesh["H"])
        angle=np.arctan((x-xc)/np.sqrt(rad));height=top-bottom
        if min(height)<=0:continue
        zq=(top+bottom)[:,None]/2+height[:,None]/2*quad
        pq=interp(np.broadcast_to(x[:,None],zq.shape),zq)
        if not np.isfinite(pq).all():continue
        h=horizon(zq);theta=constitutive(pq,h)[3]
        gamma=MAT["gamma_d"][h]+9.81*theta
        if homogeneous is not None:gamma[:]=homogeneous["gamma"]
        W=b*height/2*np.sum(gamma*weights,axis=1)
        pb=interp(x,bottom)
        if not np.isfinite(pb).all():continue
        se=constitutive(pb,horizon(bottom))[4]
        u=9.81*se*pb
        cb=np.asarray(ci(x,bottom));ph=np.deg2rad(pi(x,bottom))
        if homogeneous is not None:cb[:]=homogeneous["c"];ph[:]=np.deg2rad(homogeneous["phi"]);u[:]=0
        driving=sum(W*np.sin(angle))
        if driving<=0:continue
        F=1.5
        for _ in range(150):
            denom=np.cos(angle)+np.sin(angle)*np.tan(ph)/F
            if min(denom)<=.05:break
            new=sum((cb*b+np.maximum(W-u*b,0.)*np.tan(ph))/denom)/driving
            if new<=0 or not np.isfinite(new):break
            if abs(new-F)<1e-6:
                if new<best:best=float(new);critical=(xc,zc,R,left,right)
                break
            F=.5*F+.5*new
    if not np.isfinite(best):raise RuntimeError("No admissible circular slip surface resolved")
    return dict(fs=best,circle=critical,n_surfaces=len(circles(mesh["beta"],mesh["H"])))
