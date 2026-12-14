"""Frozen benchmark constants, conforming PSLG meshes and device quadrature."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon, LineString, Point
from shapely.ops import split

HERE=Path(__file__).resolve().parent
LOCAL_VENDOR=HERE/"vendor/xslope-1.1.0"
if LOCAL_VENDOR.exists(): sys.path.insert(0,str(LOCAL_VENDOR))

MAT=dict(ks=np.array([1e-6,3e-7,3e-6,5e-7]),c=np.array([25.,12.,18.,80.]),
         phi=np.array([32.,27.,31.,38.]),tr=np.array([.08,.10,.06,.02]),
         ts=np.array([.40,.45,.38,.15]),alpha=np.array([.60,.25,.80,.15]),
         n=np.array([1.45,1.35,1.60,1.40]),E=np.array([1e5,6e4,2e5,2e6]),
         gamma_d=np.array([17.,16.5,18.,22.]))


def horizon(z): return np.searchsorted(-np.array([55.,40.,20.]),-np.asarray(z),side="right")


def surface(x,beta,H=60.): return np.clip(np.asarray(x)*np.tan(np.deg2rad(beta)),0,H)


def geometry(beta,size=10.,bounds=(-120.,300.,-60.),H=60.,interfaces=(20.,40.,55.)):
    import triangle
    xl,xr,zb=bounds; crest=H/np.tan(np.deg2rad(beta))
    coordinates=[(xl,zb),(xr,zb),(xr,H),(crest,H),(0.,0.),(xl,0.)]
    # Remove consecutive duplicate coordinates in the base-at-toe benchmark.
    coordinates=[p for i,p in enumerate(coordinates) if p!=coordinates[i-1]]
    poly=Polygon(coordinates)
    if not poly.is_valid: poly=poly.buffer(0)
    pieces=[poly]
    for level in interfaces:
        updated=[]
        for piece in pieces:
            updated.extend(split(piece,LineString([(xl-1,level),(xr+1,level)])).geoms)
        pieces=updated
    points=[]; point_ids={};segments=set();regions=[]
    def pid(point):
        key=tuple(np.round(point,10))
        if key not in point_ids: point_ids[key]=len(points);points.append(key)
        return point_ids[key]
    for piece in pieces:
        ring=list(piece.exterior.coords)[:-1]
        ids=[pid(p) for p in ring]
        segments.update(tuple(sorted((a,b))) for a,b in zip(ids,ids[1:]+ids[:1]) if a!=b)
        rep=piece.representative_point();regions.append([rep.x,rep.y,int(horizon(rep.y))+1,size**2/2])
    result=triangle.triangulate(dict(vertices=np.array(points),segments=np.array(sorted(segments)),regions=np.array(regions)),f"pAq28a{size**2/2:.12g}")
    nodes=np.asarray(result["vertices"]);tri=np.asarray(result["triangles"],dtype=int)
    coords=nodes[tri]
    signed=np.cross(coords[:,1]-coords[:,0],coords[:,2]-coords[:,0])
    reverse=signed<0;tri[reverse]=tri[reverse][:,[0,2,1]];coords=nodes[tri]
    area=np.abs(signed)/2
    grad=np.stack([np.stack([coords[:,1,1]-coords[:,2,1],coords[:,2,0]-coords[:,1,0]],axis=1),
                   np.stack([coords[:,2,1]-coords[:,0,1],coords[:,0,0]-coords[:,2,0]],axis=1),
                   np.stack([coords[:,0,1]-coords[:,1,1],coords[:,1,0]-coords[:,0,0]],axis=1)],axis=1)/(2*area[:,None,None])
    edges=np.sort(np.vstack([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]),axis=1)
    unique,counts=np.unique(edges,axis=0,return_counts=True); boundary=unique[counts==1]
    mid=nodes[boundary].mean(axis=1)
    lateral=np.isclose(mid[:,0],xl)|np.isclose(mid[:,0],xr)
    bottom=np.isclose(mid[:,1],zb)
    top=boundary[~lateral&~bottom]
    assert np.isclose(area.sum(),poly.area,rtol=1e-9)
    return dict(nodes=nodes,tri=tri,area=area,grad=grad,centres=coords.mean(axis=1),
                material=horizon(coords.mean(axis=1)[:,1]),top_edges=top,boundary_edges=boundary,
                beta=float(beta),size=float(size),bounds=np.array(bounds),H=H)


def quadratic_mesh(mesh):
    nodes=list(mesh["nodes"]);mid={};elements=[]
    for row in mesh["tri"]:
        extra=[]
        for a,b in [(row[0],row[1]),(row[1],row[2]),(row[2],row[0])]:
            key=tuple(sorted((int(a),int(b))))
            if key not in mid:mid[key]=len(nodes);nodes.append((mesh["nodes"][a]+mesh["nodes"][b])/2)
            extra.append(mid[key])
        elements.append([*row,*extra,-1,-1,-1])
    return dict(nodes=np.array(nodes),elements=np.array(elements,dtype=int),element_types=np.full(len(elements),6),
                element_materials=mesh["material"]+1)


def device_weights(mesh,L,q):
    nodes,tri=mesh["nodes"],mesh["tri"]
    pump=np.zeros(len(nodes));drain=np.zeros(len(nodes))
    disk=Point(140,10).buffer(2.,quad_segs=48)
    start=np.array([15/np.tan(np.deg2rad(mesh["beta"])),15.])
    vector=np.array([np.cos(np.deg2rad(5)),np.sin(np.deg2rad(5))])
    strip=LineString([start,start+L*vector]).buffer(.25,cap_style=2) if L else None
    for e,indices in enumerate(tri):
        poly=Polygon(nodes[indices])
        if q and poly.intersects(disk):
            sub=poly.intersection(disk)
            if sub.area:
                centre=np.array(sub.centroid.coords[0]);N=1/3+mesh["grad"][e]@(centre-mesh["centres"][e])
                pump[indices]+=sub.area*N
        if L and poly.intersects(strip):
            sub=poly.intersection(strip)
            if sub.area:
                centre=np.array(sub.centroid.coords[0]);N=1/3+mesh["grad"][e]@(centre-mesh["centres"][e])
                drain[indices]+=sub.area*N
    if q:
        if pump.sum()<=0:raise ValueError("Pump support outside mesh")
        pump*=q/pump.sum()
    if L:
        if drain.sum()<.95*.5*L: raise ValueError("Drain support substantially clipped by domain")
        # The strip intersects the free face at its outlet. Preserve prescribed
        # integrated conductance despite this small geometric end truncation.
        drain*=2e-7*(.5*L)/drain.sum()
    return pump,drain


def cost(beta,L,q):
    area=60**2/2*(1/np.tan(np.deg2rad(beta))-1/np.tan(np.deg2rad(50)))
    return float(5*area+100*L+500*(q>0)+.15/3.6e6*1000*9.81*q*40*(365*86400)/.65)


def designs():
    # Pilot revision: original 2e-5/5e-5 rates depleted the extraction zone.
    return np.array([(b,L,q) for b in [35.,42.5,50.] for L in [0.,15.,30.] for q in [0.,2e-6,5e-6]])
