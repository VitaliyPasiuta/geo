"""Deterministic geometry kernel: WGS84 lon/lat in, metres out."""
import math

import numpy as np
import shapely
from pyproj import Geod, Transformer
from shapely.geometry import MultiPoint, Polygon
from shapely.ops import nearest_points

GEOD = Geod(ellps="WGS84")
WINDS = ["північ", "північний схід", "схід", "південний схід", "південь", "південний захід", "захід", "північний захід"]


def local_proj(geom):
    """(to_m, to_deg): local azimuthal-equidistant projection centred on geom's centroid."""
    c = geom.centroid
    t = Transformer.from_crs("EPSG:4326", f"+proj=aeqd +lat_0={c.y} +lon_0={c.x} +datum=WGS84 +units=m", always_xy=True)

    def run(direction):
        return lambda g: shapely.transform(g, lambda xy: np.column_stack(t.transform(xy[:, 0], xy[:, 1], direction=direction)))

    return run("FORWARD"), run("INVERSE")


def _arc(lon, lat, radius_m, azimuths):
    n = len(azimuths)
    lons, lats, _ = GEOD.fwd(np.full(n, lon), np.full(n, lat), azimuths, np.full(n, radius_m))
    return list(zip(lons.tolist(), lats.tolist()))


def circle(lon, lat, radius_m, n=64):
    return Polygon(_arc(lon, lat, radius_m, np.linspace(0, 360, n, endpoint=False)))


def sector(lon, lat, radius_m, az_from, az_to, n=33):
    span = (az_to - az_from) % 360 or 360
    if span == 360:
        return circle(lon, lat, radius_m)
    return Polygon([(lon, lat)] + _arc(lon, lat, radius_m, az_from + np.linspace(0, span, n)))


def offset(lon, lat, bearing_deg, distance_m):
    lon2, lat2, _ = GEOD.fwd(lon, lat, bearing_deg, distance_m)
    return lon2, lat2


def _dense(coords, max_seg_m):
    pts = [c[:2] for c in coords]
    out = [pts[0]]
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        d = GEOD.inv(x0, y0, x1, y1)[2]
        if d > max_seg_m:
            out.extend(GEOD.npts(x0, y0, x1, y1, math.ceil(d / max_seg_m) - 1))
        out.append((x1, y1))
    return out


def densify(geom, max_seg_m=5000.0):
    if geom.is_empty or geom.geom_type == "Point":
        return geom
    if hasattr(geom, "geoms"):
        return type(geom)([densify(g, max_seg_m) for g in geom.geoms])
    if geom.geom_type == "Polygon":
        return Polygon(_dense(geom.exterior.coords, max_seg_m), [_dense(r.coords, max_seg_m) for r in geom.interiors])
    return type(geom)(_dense(geom.coords, max_seg_m))


def buffer_m(geom, distance_m):
    to_m, to_deg = local_proj(geom)
    return to_deg(to_m(geom).buffer(distance_m, quad_segs=16))


def _ring_area(ring):
    return abs(GEOD.polygon_area_perimeter(*ring.xy)[0])


def area_m2(geom):
    if geom.is_empty:
        return 0.0
    if hasattr(geom, "geoms"):
        return sum(area_m2(g) for g in geom.geoms)
    if geom.geom_type != "Polygon":
        return 0.0
    # rings measured separately: shapely does not guarantee holes are wound opposite to the shell
    return _ring_area(geom.exterior) - sum(_ring_area(r) for r in geom.interiors)


def length_m(geom):
    if geom.is_empty or geom.geom_type == "Point":
        return 0.0
    if hasattr(geom, "geoms"):
        return sum(length_m(g) for g in geom.geoms)
    if geom.geom_type == "Polygon":
        return length_m(geom.boundary)
    return GEOD.line_length(*geom.xy)


def distance_m(a, b):
    if a.intersects(b):
        return 0.0
    # shortcut: nearest pair is picked in a planar AEQD around the midpoint (then measured geodesically); fine up to a few hundred km, upgrade for continental spans
    to_m, to_deg = local_proj(MultiPoint([a.centroid, b.centroid]))
    p, q = (to_deg(g) for g in nearest_points(to_m(a), to_m(b)))
    return GEOD.inv(p.x, p.y, q.x, q.y)[2]


def bearing_deg(a, b):
    p, q = a.centroid, b.centroid
    if p.equals(q):
        return 0.0
    return GEOD.inv(p.x, p.y, q.x, q.y)[0] % 360


def heading_name(deg):
    return WINDS[int((deg % 360 + 22.5) // 45) % 8]


def validate(geom):
    warnings = []
    if geom.is_empty:
        return geom, ["геометрія порожня"]
    w, s, e, n = geom.bounds
    if w < -180 or e > 180 or s < -90 or n > 90:
        warnings.append("координати поза межами WGS84 (довгота −180..180, широта −90..90) — можливо, переплутано порядок")
    if not geom.is_valid:
        reason = shapely.is_valid_reason(geom)
        dim = shapely.get_dimensions(geom)
        geom = shapely.make_valid(geom)
        if geom.geom_type == "GeometryCollection":
            # make_valid may leave lower-dimension debris (e.g. a dangling edge of a polygon); keep the parts of the original dimension
            geom = shapely.union_all([g for g in geom.geoms if shapely.get_dimensions(g) == dim])
        what = "самоперетин" if "Self-intersection" in reason else reason
        warnings.append(f"геометрію виправлено ({what}); тепер це {geom.geom_type}")
    return geom, warnings


def combine(op, a, b):
    if op not in ("intersection", "union", "difference"):
        raise ValueError(f"невідома операція {op}; доступні: intersection, union, difference")
    return getattr(a, op)(b)


def measure(geom):
    empty = geom.is_empty
    c = geom.centroid
    return {
        "type": geom.geom_type,
        "area_m2": area_m2(geom),
        "length_m": length_m(geom),
        "bbox": None if empty else list(geom.bounds),
        "centroid": None if empty else [c.x, c.y],
        "vertices": int(shapely.get_num_coordinates(geom)),
        "valid": bool(geom.is_valid),
    }


def _overlap(a, b):
    da, db = shapely.get_dimensions(a), shapely.get_dimensions(b)
    if da == db == 2:
        area, aa, ab = area_m2(a.intersection(b)), area_m2(a), area_m2(b)
        return {"area_m2": area, "share_of_a": area / aa if aa else 0.0, "share_of_b": area / ab if ab else 0.0}
    if {da, db} == {1, 2}:
        line = a if da == 1 else b
        inside, total = length_m(a.intersection(b)), length_m(line)
        return {"length_m": inside, "share_of_a" if da == 1 else "share_of_b": inside / total if total else 0.0}
    return None


def relate(a, b, tolerance_m=1.0):
    intersects = bool(a.intersects(b))
    dist = distance_m(a, b)
    relation = next((r for r in ("equals", "within", "contains", "crosses", "overlaps", "touches") if getattr(a, r)(b)), None)
    if relation is None:
        relation = "overlaps" if intersects else "touches" if dist <= tolerance_m else "disjoint"
    bearing = bearing_deg(a, b)
    return {
        "relation": relation,
        "intersects": intersects,
        "distance_m": dist,
        "bearing_deg": bearing,
        "direction": heading_name(bearing),
        "overlap": _overlap(a, b) if intersects else None,
        "de9im": a.relate(b),
    }


def segment_m(line, start_m: float, end_m: float):
    """Відрізок лінії (або мультилінії, частини по черзі) від start_m до end_m метрів від початку; за межею — до кінця лінії."""
    from shapely.ops import substring
    to_m, to_deg = local_proj(line)
    lm = to_m(line)
    if lm.geom_type == "MultiLineString":
        lm = shapely.line_merge(lm)
    if lm.geom_type != "LineString":
        raise ValueError("відрізок береться лише з неперервної лінії; ця складається з кількох окремих частин")
    if start_m >= lm.length:
        raise ValueError(f"лінія коротша ({lm.length:.0f} м), ніж початок відрізка ({start_m:.0f} м)")
    return to_deg(substring(lm, max(0.0, start_m), min(end_m, lm.length)))


def point_along_m(line, dist_m: float):
    """Точка на лінії (або мультилінії, частини по черзі) за dist_m метрів від початку; за межею — кінець лінії."""
    to_m, to_deg = local_proj(line)
    lm = to_m(line)
    if lm.geom_type == "MultiLineString":
        lm = shapely.line_merge(lm)
    return to_deg(lm.interpolate(max(0.0, float(dist_m))))
