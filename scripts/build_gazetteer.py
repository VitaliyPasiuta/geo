"""Build data/gazetteer/{adm1.geojson,places.json} from an ADM1 pack (manifest.json, geometry.geo.json, regions/*.json).
Usage: python scripts/build_gazetteer.py PACK_DIR"""
import json
import sys
from pathlib import Path

import shapely
from shapely.geometry import mapping, shape
from shapely.ops import unary_union

OUT = Path(__file__).resolve().parent.parent / "data" / "gazetteer"


def polygonal(geom):
    geom = shapely.make_valid(geom)
    if geom.geom_type == "GeometryCollection":  # make_valid leaves stray lines on some units
        geom = unary_union([g for g in geom.geoms if g.geom_type in ("Polygon", "MultiPolygon")])
    return shapely.orient_polygons(geom)  # source rings are flipped for d3


def main(src, out=OUT):
    src = Path(src)
    if not (src / "manifest.json").exists():
        print(f"джерело не знайдено: {src}", file=sys.stderr)
        return 1
    units = {u["key"]: u for u in json.loads((src / "manifest.json").read_text("utf-8"))["units"]}
    features, places = [], []
    for f in json.loads((src / "geometry.geo.json").read_text("utf-8"))["features"]:
        unit = units[f["properties"]["key"]]
        geom = polygonal(shape(f["geometry"]))
        features.append({"type": "Feature", "geometry": mapping(geom),
                         "properties": {"key": unit["key"], "name": unit["name"], "aliases": unit["aliases"]}})
        p = geom.representative_point()
        places.append({"name": unit["name"], "kind": "oblast", "admin": None, "lon": round(p.x, 5),
                       "lat": round(p.y, 5), "rank": 25, "aliases": unit["aliases"]})
    for path in sorted((src / "regions").glob("UA-*.json")):
        pack = json.loads(path.read_text("utf-8"))
        for lab in pack["labels"]:
            places.append({"name": lab["name"], "kind": "settlement", "admin": units[pack["key"]]["name"],
                           "lon": lab["longitude"], "lat": lab["latitude"], "rank": lab["rank"], "aliases": []})
    out.mkdir(parents=True, exist_ok=True)
    (out / "adm1.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": features}, ensure_ascii=False), "utf-8")
    (out / "places.json").write_text(json.dumps(places, ensure_ascii=False, indent=0), "utf-8")
    print(f"adm1: {len(features)} одиниць, places: {len(places)} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]) if len(sys.argv) == 2 else __doc__)
