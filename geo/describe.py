"""Compact factual Ukrainian description of a geometry: numbers in `facts`, the same numbers worded in `text`."""
import shapely
from shapely.geometry import Point

# layer name -> (1, 2-4, 5+) forms; other layers fall back to "об'єкт шару <name>"
LAYER_WORDS = {
    "roads": ("дорогу", "дороги", "доріг"),
    "water": ("водний об'єкт", "водні об'єкти", "водних об'єктів"),
    "places": ("населений пункт", "населені пункти", "населених пунктів"),
}
OBJ_WORDS = ("об'єкт", "об'єкти", "об'єктів")


def _plural(n, forms):
    if n % 10 == 1 and n % 100 != 11:
        return forms[0]
    return forms[1] if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14) else forms[2]


def _dist(m):
    return f"{m:.0f} м" if m < 1000 else f"{m / 1000:.2f} км" if m < 10000 else f"{m / 1000:.1f} км"


def _area(m2):
    return f"{m2:.0f} м²" if m2 < 10000 else f"{m2 / 1e6:.2f} км²"


def _region(admin):
    return f"{admin} область" if admin.endswith("ька") else admin


def _near(gazetteer, lon, lat):
    hit = gazetteer.nearest(lon, lat, 1) if gazetteer else []
    if not hit:
        return None, ""
    fact = {k: hit[0][k] for k in ("name", "kind", "distance_m", "direction")}
    # "н.п." keeps the place name in the nominative, no declension needed
    return fact, f"за {_dist(fact['distance_m'])} на {fact['direction']} від н.п. {fact['name']}"


def _layers(store, geom, areal):
    from geo import ops
    facts, parts = {}, []
    for layer in store.layers() if store else []:
        hits = store.query_layer(layer["name"], geom=geom)
        if not hits:
            continue
        fact = {"count": len(hits)}
        words = LAYER_WORDS.get(layer["name"])
        part = f"{len(hits)} {_plural(len(hits), words)}" if words else \
            f"{len(hits)} {_plural(len(hits), OBJ_WORDS)} шару {layer['name']}"
        lines = [h["geom"] for h in hits if shapely.get_dimensions(h["geom"]) == 1]
        if areal and lines:
            fact["inside_m"] = round(sum(ops.length_m(g.intersection(geom)) for g in lines), 1)
            part += f" ({_dist(fact['inside_m'])} усередині)"
        facts[layer["name"]] = fact
        parts.append(part)
    return facts, parts


def describe_geom(geom, *, name=None, gazetteer=None, store=None):
    from geo import ops
    from geo.crs import format_coords
    if geom is None or geom.is_empty:
        return {"text": "Порожня геометрія.", "facts": {"type": getattr(geom, "geom_type", None), "empty": True}}
    m = ops.measure(geom)
    lon, lat = m["centroid"]
    fmt = format_coords(lon, lat)
    admin = gazetteer.admin_of(lon, lat) if gazetteer else None
    label = f" «{name}»" if name else ""
    dim = shapely.get_dimensions(geom)
    facts = {"type": m["type"], "name": name, "centroid": [lon, lat], "dd": fmt["dd"], "utm": fmt["utm"], "admin": admin}
    here = f"{fmt['dd']} (UTM {fmt['utm']})"

    if dim == 0:
        facts["nearest"], near = _near(gazetteer, lon, lat)
        text = [f"Точка{label}: {here}" + (f", {near}." if near else ".")]
    elif dim == 1:
        coords = shapely.get_coordinates(geom)
        (lon0, lat0), (lon1, lat1) = coords[0], coords[-1]
        facts.update(length_m=round(m["length_m"], 1), vertices=m["vertices"])
        text = [f"Лінія{label} завдовжки {_dist(m['length_m'])}, {m['vertices']} "
                f"{_plural(m['vertices'], ('вершина', 'вершини', 'вершин'))}."]
        ends = []
        for key, word, x, y in (("start", "початок", lon0, lat0), ("end", "кінець", lon1, lat1)):
            fact, near = _near(gazetteer, x, y)
            facts[key] = {"lon": float(x), "lat": float(y), "nearest": fact}
            if near:
                ends.append(f"{word} {near}")
        if ends:
            text.append("; ".join(ends).replace("п", "П", 1) + ".")
        if (lon0, lat0) != (lon1, lat1):
            facts["bearing_deg"] = round(ops.bearing_deg(Point(lon0, lat0), Point(lon1, lat1)), 1)
            facts["direction"] = ops.heading_name(facts["bearing_deg"])
            text.append(f"Загальний напрямок — на {facts['direction']} (азимут {facts['bearing_deg']:.0f}°).")
    else:
        w, s, e, n = m["bbox"]
        facts.update(area_m2=round(m["area_m2"], 1), perimeter_m=round(m["length_m"], 1), bbox=m["bbox"],
                     width_m=round(ops.distance_m(Point(w, lat), Point(e, lat)), 1),
                     height_m=round(ops.distance_m(Point(lon, s), Point(lon, n)), 1))
        facts["nearest"], near = _near(gazetteer, lon, lat)
        text = [f"Полігон{label} площею {_area(m['area_m2'])}, габарити {facts['width_m'] / 1000:.2f} × "
                f"{facts['height_m'] / 1000:.2f} км (захід–схід × південь–північ).",
                f"Центр: {here}" + (f", {near}." if near else ".")]
    if admin:
        text.append(f"Регіон: {_region(admin)}.")
    if dim > 0:
        facts["layers"], parts = _layers(store, geom, dim == 2)
        if parts:
            text.append(f"Перетинає {', '.join(parts)}.")
    return {"text": " ".join(text), "facts": facts}
