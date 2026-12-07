"""Session object store (ids instead of coordinates for the model) plus static STRtree layers."""
import itertools
import json
import os
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.geometry import mapping, shape
from shapely.geometry.base import BaseGeometry
from shapely.strtree import STRtree

from . import ops

# mid-luminance saturated hues: readable on both light and dark basemaps
PALETTE = ["#e6194b", "#2f9e44", "#4c7cf0", "#f58231", "#b04fd8", "#12a5b8", "#e64980", "#c99700"]
PREFIX = {0: "pt", 1: "ln", 2: "pg"}


@dataclass
class Obj:
    id: str
    geom: BaseGeometry
    name: str | None = None
    kind: str | None = None
    origin: str | None = None
    props: dict = field(default_factory=dict)
    shown: bool = True
    color: str = PALETTE[0]


class Store:
    def __init__(self):
        self.version = 0
        self._objs: dict[str, Obj] = {}
        self._n = 0
        self._colors = itertools.cycle(PALETTE)
        self._layers: dict[str, tuple[list, list, STRtree]] = {}

    def fork(self):
        """Порожня сцена з тими самими шарами (сеанс сервісу)."""
        s = Store()
        s._layers = self._layers
        return s

    def put(self, geom, *, name=None, kind=None, origin=None, props=None, id=None, shown=True):
        geom, _ = ops.validate(geom)
        if geom.is_empty:
            raise ValueError("порожню геометрію не можна зберегти")
        if id is None:
            self._n += 1
            while (id := f"{PREFIX[shapely.get_dimensions(geom)]}{self._n}") in self._objs:
                self._n += 1
        old = self._objs.get(id)
        obj = Obj(id, geom, name, kind, origin, dict(props or {}), shown, old.color if old else next(self._colors))
        self._objs[id] = obj
        self.version += 1
        return obj

    def get(self, id):
        if id not in self._objs:
            raise KeyError(f"об'єкт {id} не знайдено; відомі: {', '.join(self._objs) or '—'}")
        return self._objs[id]

    def has(self, id):
        return id in self._objs

    def delete(self, id):
        self.get(id)
        del self._objs[id]
        self.version += 1

    def clear(self):
        self._objs.clear()  # the id counter keeps running so a stale id never points at a new object
        self.version += 1

    def ids(self):
        return list(self._objs)

    def summary(self, id):
        o = self.get(id)
        m = ops.measure(o.geom)
        dim = shapely.get_dimensions(o.geom)
        return {
            "id": o.id, "type": m["type"], "kind": o.kind, "name": o.name, "origin": o.origin,
            "area_km2": round(m["area_m2"] / 1e6, 6) if dim == 2 else None,
            "length_km": round(m["length_m"] / 1e3, 4) if dim >= 1 else None,
            "bbox": [round(v, 7) for v in m["bbox"]], "centroid": [round(v, 7) for v in m["centroid"]],
            "vertices": m["vertices"], "shown": o.shown, "color": o.color,
        }

    def feature(self, id):
        return {"type": "Feature", "id": id, "geometry": mapping(self.get(id).geom), "properties": self.summary(id)}

    def feature_collection(self, ids=None, shown_only=True):
        ids = self.ids() if ids is None else ids
        return {"type": "FeatureCollection", "features": [self.feature(i) for i in ids if not shown_only or self.get(i).shown]}

    def add_layer(self, name, items):
        geoms = [g for g, _ in items]
        self._layers[name] = (geoms, [p for _, p in items], STRtree(geoms))
        self.version += 1

    def load_geojson_layer(self, name, path):
        if not os.path.exists(path):
            return 0
        with open(path, encoding="utf-8") as f:
            features = json.load(f)["features"]
        items = [(shape(ft["geometry"]), ft.get("properties") or {}) for ft in features if ft.get("geometry")]
        self.add_layer(name, items)
        return len(items)

    def layers(self):
        return [{"name": n, "count": len(layer[0])} for n, layer in self._layers.items()]

    def _within(self, layer, geom, radius_m):
        geoms, _, tree = layer
        # the candidate buffer is a polygon inscribed in the true circle, hence the 1% pad before the exact filter
        idx = np.sort(tree.query(ops.buffer_m(geom, radius_m * 1.01), predicate="intersects"))
        to_m, _ = ops.local_proj(geom)
        dist = shapely.distance(to_m(geom), to_m(np.array([geoms[i] for i in idx], dtype=object))) if len(idx) else np.array([])
        keep = dist <= radius_m
        return sorted(zip(dist[keep].tolist(), idx[keep].tolist()))

    def query_layer(self, name, geom=None, radius_m=None, k=None):
        if name not in self._layers:
            raise KeyError(f"шар {name} не знайдено; відомі: {', '.join(self._layers) or '—'}")
        layer = self._layers[name]
        geoms, props, tree = layer
        if geom is None:
            hits = [(0.0, i) for i in range(len(geoms))]
        elif radius_m is not None:
            hits = self._within(layer, geom, radius_m)
        elif k is not None:
            # metric k-nearest: grow the search radius until k features fall inside (STRtree.nearest would rank by degrees)
            r, k = 2000.0, min(k, len(geoms))
            while len(hits := self._within(layer, geom, r)) < k and r < 2e6:
                r *= 4
        else:
            hits = [(0.0, int(i)) for i in np.sort(tree.query(geom, predicate="intersects"))]
        return [{"index": i, "geom": geoms[i], "props": props[i], "distance_m": d} for d, i in hits[:k]]
