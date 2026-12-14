"""Version-3 groundwater-control geometry (benchmark recalibration).

Devices are placed in the permeable fissured-saprolite aquifer (z 20-40 m), where
mine dewatering actually operates, instead of the low-permeability bedrock used in
v1/v2 (pump at z=10, drain outlet at z=15, both below the z=20 bedrock contact).
Parameters are module-level so a benchmark configuration can set them explicitly.
"""
import numpy as np
from shapely.geometry import LineString, Point, Polygon

DRAIN_Z0 = 24.0        # outlet elevation on the face (m), fissured saprolite
DRAIN_DIP = 5.0        # rise inward (deg)
DRAIN_WIDTH = 0.5      # extraction strip (m)
DRAIN_LAMBDA = 2e-6    # sink conductance per unit strip area (1/s)
PUMP_X, PUMP_Z, PUMP_R = 110.0, 28.0, 2.0   # well screen behind the crest, fissured saprolite


def device_weights(mesh, L, q):
    nodes, tri = mesh["nodes"], mesh["tri"]
    pump = np.zeros(len(nodes)); drain = np.zeros(len(nodes))
    disk = Point(PUMP_X, PUMP_Z).buffer(PUMP_R, quad_segs=48)
    start = np.array([DRAIN_Z0 / np.tan(np.deg2rad(mesh["beta"])), DRAIN_Z0])
    vec = np.array([np.cos(np.deg2rad(DRAIN_DIP)), np.sin(np.deg2rad(DRAIN_DIP))])
    strip = LineString([start, start + L * vec]).buffer(DRAIN_WIDTH / 2, cap_style=2) if L else None
    for e, idx in enumerate(tri):
        poly = Polygon(nodes[idx])
        for flag, shape, arr in ((q, disk, pump), (L, strip, drain)):
            if flag and poly.intersects(shape):
                sub = poly.intersection(shape)
                if sub.area:
                    centre = np.array(sub.centroid.coords[0]); N = 1 / 3 + mesh["grad"][e] @ (centre - mesh["centres"][e])
                    arr[idx] += sub.area * N
    if q:
        pump *= q / pump.sum()
    if L:
        if drain.sum() < .95 * DRAIN_WIDTH * L: raise ValueError("Drain support substantially clipped")
        drain *= DRAIN_LAMBDA * (DRAIN_WIDTH * L) / drain.sum()
    return pump, drain
