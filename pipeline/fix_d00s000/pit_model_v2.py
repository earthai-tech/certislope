"""Version-2 pit discretisation: face-graded conforming meshes.

Element size grows linearly with distance from the exposed ground surface:
h(d) = min(h_max, h_surface + grading * d). The surface band, where rainfall,
suction and shallow mechanisms act, is resolved without refining the whole
domain. Version-1 `pit_model.py` is imported unchanged (constants, devices, cost).
"""
from __future__ import annotations
import numpy as np
from shapely.geometry import LineString, Point
from pit_model import geometry as geometry_v1, horizon, surface  # noqa: F401
from pit_fela import refine


def surface_line(beta, bounds=(-120., 300., -60.), H=60.):
    xl, xr, _ = bounds; crest = H / np.tan(np.deg2rad(beta))
    return LineString([(xl, 0.), (0., 0.), (crest, H), (xr, H)])


def _finish(nodes, tri, beta, bounds, H, size_tag):
    xy = nodes[tri]
    signed = (xy[:, 1, 0] - xy[:, 0, 0]) * (xy[:, 2, 1] - xy[:, 0, 1]) - (xy[:, 2, 0] - xy[:, 0, 0]) * (xy[:, 1, 1] - xy[:, 0, 1])
    rev = signed < 0; tri[rev] = tri[rev][:, [0, 2, 1]]; xy = nodes[tri]
    area = np.abs(signed) / 2
    grad = np.stack([np.stack([xy[:, 1, 1] - xy[:, 2, 1], xy[:, 2, 0] - xy[:, 1, 0]], 1),
                     np.stack([xy[:, 2, 1] - xy[:, 0, 1], xy[:, 0, 0] - xy[:, 2, 0]], 1),
                     np.stack([xy[:, 0, 1] - xy[:, 1, 1], xy[:, 1, 0] - xy[:, 0, 0]], 1)], 1) / (2 * area[:, None, None])
    edges = np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    u, cnt = np.unique(edges, axis=0, return_counts=True); boundary = u[cnt == 1]
    xl, xr, zb = bounds; mid = nodes[boundary].mean(1)
    lateral = np.isclose(mid[:, 0], xl) | np.isclose(mid[:, 0], xr); bottom = np.isclose(mid[:, 1], zb)
    return dict(nodes=nodes, tri=tri, area=area, grad=grad, centres=xy.mean(1),
                material=horizon(xy.mean(1)[:, 1]), top_edges=boundary[~lateral & ~bottom],
                boundary_edges=boundary, beta=float(beta), size=size_tag, bounds=np.array(bounds), H=H)


def _segments(nodes, tri):
    """Boundary edges and horizon interfaces, preserved during refinement."""
    edges = np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    owner = np.repeat(np.arange(len(tri))[None, :], 3, 0).ravel()
    order = np.lexsort(edges.T[::-1]); e = edges[order]; o = owner[order]
    same = np.all(e[1:] == e[:-1], axis=1)
    mat = horizon(nodes[tri].mean(1)[:, 1])
    seg = []
    i = 0
    while i < len(e):
        if i + 1 < len(e) and same[i]:
            if mat[o[i]] != mat[o[i + 1]]: seg.append(e[i])
            i += 2
        else:
            seg.append(e[i]); i += 1
    return np.array(seg)


def graded_geometry(beta, h_surface=0.5, grading=0.3, h_max=8.0, bounds=(-120., 300., -60.), H=60., passes=8):
    m = geometry_v1(beta, h_max, bounds=bounds, H=H)
    nodes, tri = m["nodes"], m["tri"]
    line = surface_line(beta, bounds, H)
    for _ in range(passes):
        cent = nodes[tri].mean(1)
        d = np.array([line.distance(Point(p)) for p in cent])
        h = np.minimum(h_max, h_surface + grading * d)
        target = np.sqrt(3) / 4 * h ** 2
        xy = nodes[tri]
        area = 0.5 * np.abs((xy[:, 1, 0] - xy[:, 0, 0]) * (xy[:, 2, 1] - xy[:, 0, 1]) - (xy[:, 2, 0] - xy[:, 0, 0]) * (xy[:, 1, 1] - xy[:, 0, 1]))
        if np.all(area <= 1.05 * target): break
        nodes, tri, _ = refine(nodes, tri, target, segments=_segments(nodes, tri))
    return _finish(nodes, tri, beta, bounds, H, f"graded:{h_surface}/{grading}/{h_max}")


def refine_by_indicator(mesh, indicator, fraction=0.3, factor=0.25, h_min=0.1):
    """Adaptive refinement: elements carrying the largest share of `indicator`
    (e.g. upper-bound dissipation) get their area multiplied by `factor`."""
    nodes, tri = mesh["nodes"], mesh["tri"]
    order = np.argsort(-indicator); cum = np.cumsum(indicator[order]) / max(indicator.sum(), 1e-300)
    pick = order[: max(1, int(np.searchsorted(cum, 1 - 1e-12) + 1))]
    pick = order[: max(1, int(fraction * len(tri)))] if len(pick) > fraction * len(tri) else pick
    target = mesh["area"].copy()
    target[pick] = np.maximum(mesh["area"][pick] * factor, np.sqrt(3) / 4 * h_min ** 2)
    target[~np.isin(np.arange(len(tri)), pick)] = mesh["area"][~np.isin(np.arange(len(tri)), pick)] * 1.0001
    n, t, _ = refine(nodes, tri, target, segments=_segments(nodes, tri))
    return _finish(n, t, mesh["beta"], tuple(mesh["bounds"]), mesh["H"], str(mesh["size"]) + "+adapt")
