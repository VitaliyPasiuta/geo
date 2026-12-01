"""Place names and oblast lookup: OSM places of the demo area + the ukraine-adm1 pack (see scripts/build_gazetteer.py)."""
import difflib
import json
import re
from pathlib import Path

import numpy as np
import shapely
from pyproj import Geod
from shapely.geometry import shape

ROOT = Path(__file__).resolve().parent.parent
GEOD = Geod(ellps="WGS84")
WINDS = ["північ", "північний схід", "схід", "південний схід", "південь", "південний захід", "захід", "північний захід"]
OSM_RANK = {"city": 26, "town": 30, "village": 40}
EMPTY_FC = {"type": "FeatureCollection", "features": []}

# BGN/PCGN romanisation, the one the pack labels use ("Slovyansk", "Makiyivka")
_LAT = dict(zip("абвгґдезиіклмнопрстуфь", "abvhgdezyiklmnoprstuf "), є="ye", ж="zh", ї="yi", й="y", х="kh",
            ц="ts", ч="ch", ш="sh", щ="shch", ю="yu", я="ya")
_LAT["ь"] = ""


def _norm(text):
    return " ".join(re.sub(r"['’ʼ`‘´]", "", str(text).casefold()).split())


def _latin(key):
    return "".join(_LAT.get(c, c) for c in key)


def _wind(azimuth):
    return WINDS[round(azimuth % 360 / 45) % 8]


def _load(path):
    try:
        return json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        return None


class Gazetteer:
    def __init__(self, osm_dir="data/osm", gaz_dir="data/gazetteer"):
        osm_dir, gaz_dir = ROOT / osm_dir, ROOT / gaz_dir  # absolute arguments win, relative ones are repo-relative
        self._adm1 = _load(gaz_dir / "adm1.geojson") or EMPTY_FC
        self._adm_names = [f["properties"]["name"] for f in self._adm1["features"]]
        self._adm_tree = shapely.STRtree([shape(f["geometry"]) for f in self._adm1["features"]])
        self.places = []
        for f in (_load(osm_dir / "places.geojson") or EMPTY_FC)["features"]:
            p, g = f["properties"], f["geometry"]
            if p.get("name") and g and g["type"] == "Point":
                lon, lat = g["coordinates"][:2]
                self.places.append({"name": p["name"], "kind": p.get("place") or "place", "admin": self.admin_of(lon, lat),
                                    "lon": lon, "lat": lat, "rank": OSM_RANK.get(p.get("place"), 50), "aliases": []})
        self.places += _load(gaz_dir / "places.json") or []
        self._keys = {}  # normalised name / alias / romanised name -> place indexes
        for i, p in enumerate(self.places):
            for text in [p["name"], *p["aliases"]]:
                key = _norm(text)
                for k in {key, _latin(key)}:
                    self._keys.setdefault(k, set()).add(i)
        self._settled = np.array([i for i, p in enumerate(self.places) if p["kind"] != "oblast"], dtype=int)
        self._lon = np.array([self.places[i]["lon"] for i in self._settled])
        self._lat = np.array([self.places[i]["lat"] for i in self._settled])

    def _out(self, i, score=None, distance_m=None, direction=None):
        p = self.places[i]
        return {"ref": f"place:{i}", "name": p["name"], "kind": p["kind"], "admin": p["admin"], "lon": p["lon"],
                "lat": p["lat"], "score": score, "distance_m": distance_m, "direction": direction}

    def search(self, query, near=None, limit=5):
        q = _norm(query)
        if not q:
            return []
        forms = {q, _latin(q)}
        scores = {}

        def hit(key, score):
            for i in self._keys[key]:
                scores[i] = max(scores.get(i, 0.0), score)

        for key in self._keys:
            if key in forms:
                hit(key, 1.0)
            elif any(key.startswith(f) for f in forms):
                hit(key, 0.9)
            elif any(f in key for f in forms):
                hit(key, 0.8)
        for f in forms if not scores else ():  # fuzzy only as a fallback: shared words like "область" are noise
            for key in difflib.get_close_matches(f, list(self._keys), n=20, cutoff=0.8):
                hit(key, round(0.75 * difflib.SequenceMatcher(None, f, key).ratio(), 3))
        out = []
        for i, score in scores.items():
            p = self.places[i]
            if near is None:
                out.append((-score, 0.0, p["rank"], self._out(i, score)))
            else:
                az, _, d = GEOD.inv(near[0], near[1], p["lon"], p["lat"])
                out.append((-score, d, p["rank"], self._out(i, score, round(d, 1), _wind(az))))
        out.sort(key=lambda t: t[:3])
        return [t[3] for t in out[:limit]]

    def nearest(self, lon, lat, k=1):
        n = len(self._settled)
        if not n:
            return []
        az, _, d = GEOD.inv(self._lon, self._lat, np.full(n, lon), np.full(n, lat))
        return [self._out(int(self._settled[j]), None, round(float(d[j]), 1), _wind(float(az[j])))
                for j in np.argsort(d, kind="stable")[:k]]

    def admin_of(self, lon, lat):
        hits = self._adm_tree.query(shapely.Point(lon, lat), predicate="intersects")
        return self._adm_names[int(hits[0])] if len(hits) else None

    def adm1_geojson(self):
        return self._adm1
