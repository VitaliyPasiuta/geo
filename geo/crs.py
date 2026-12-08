"""Coordinate text parsing/formatting and azimuth conversion (WGS84, UTM, UCS-2000 / SK-42 Gauss-Kruger)."""
import re

from pyproj import Proj, Transformer

UA_BBOX = (22.1, 44.1, 40.3, 52.4)
CRS_HINTS = ("wgs84", "ucs2000", "sk42", "utm")
GK = {"ucs2000": ("UCS-2000", 5558), "sk42": ("SK-42", 28400)}  # EPSG = base + zone (zones 4..7)
UTM_BANDS = "CDEFGHJKLMNPQRSTUVWX"

_N = r"\d+(?:[.,]\d+)?"
_TAG = (r"(?:latitude|longitude|lat|lon|lng|широта|довгота|пн\.?\s*ш|пд\.?\s*ш|сх\.?\s*д|зх\.?\s*д"
        r"|пн|пд|сх|зх|ш|д|[nsewxy])(?![^\W\d_])")
_AXIS = {**dict.fromkeys(["latitude", "lat", "широта", "ш", "n", "пн", "пнш"], ("lat", 1)), **dict.fromkeys(["s", "пд", "пдш"], ("lat", -1)),
         **dict.fromkeys(["longitude", "lon", "lng", "довгота", "д", "e", "сх", "схд"], ("lon", 1)), **dict.fromkeys(["w", "зх", "зхд"], ("lon", -1))}


def _comp(i):
    # a label goes either before or after its number, never both — otherwise "N48° E37°" would read E as the first number's suffix
    return (rf"(?:(?P<pre{i}>{_TAG})\.?\s*[=:]?\s*)?(?P<d{i}>[-+]?{_N})\s*"
            rf"(?P<deg{i}>[°º]\s*(?:(?P<m{i}>{_N})\s*['′’]\s*)?(?:(?P<s{i}>{_N})\s*(?:[\"″”]|'')\s*)?)?"
            rf"(?(pre{i})|(?:(?P<post{i}>{_TAG})\.?)?)")


_PAIR = re.compile(rf"\s*{_comp(1)}(?:\s*[;,/]\s*|\s+|(?<=\D)){_comp(2)}\s*", re.I)
_UTM = re.compile(rf"\s*(\d{{1,2}})\s*([C-HJ-NP-X])?\s+(\d{{6}}(?:[.,]\d+)?)\s*[;,\s]\s*(\d{{6,7}}(?:[.,]\d+)?)\s*", re.I)
_MGRS = re.compile(r"\s*(\d{1,2})\s*([C-HJ-NP-X])\s*([A-HJ-NP-Z])([A-HJ-NP-V])\s*((?:\d\s*){2,10})", re.I)
_MGRS_COLS = ("STUVWXYZ", "ABCDEFGH", "JKLMNPQR")   # літери стовпців 100 км за zone % 3
_MGRS_ROWS = "ABCDEFGHJKLMNPQRSTUV"                   # літери рядів 100 км; у парних зонах відлік зсунуто на 5 (з F)


def _mgrs(m):
    """MGRS → (lon, lat, точність у метрах). Через UTM: квадрат 100 км з двох літер, північ — найменша, що лягає в смугу широт."""
    zone, band, col, row = int(m[1]), m[2].upper(), m[3].upper(), m[4].upper()
    digits = re.sub(r"\s", "", m[5])
    if not 1 <= zone <= 60 or len(digits) % 2:
        raise ValueError(f"MGRS «{m[0].strip()}»: зона 1–60 і парна кількість цифр (схід і північ порівну)")
    if col not in _MGRS_COLS[zone % 3]:
        raise ValueError(f"MGRS «{m[0].strip()}»: літера стовпця {col} не буває в зоні {zone}")
    k = len(digits) // 2
    scale = 10 ** (5 - k)
    east = (_MGRS_COLS[zone % 3].index(col) + 1) * 100_000 + int(digits[:k] or 0) * scale
    north = ((_MGRS_ROWS.index(row) - (5 if zone % 2 == 0 else 0)) % 20) * 100_000 + int(digits[k:] or 0) * scale
    epsg = (32600 if band >= "N" else 32700) + zone
    lat0 = -80 + 8 * UTM_BANDS.index(band)              # південна межа смуги
    lon0 = zone * 6 - 183                               # осьовий меридіан: північ на межі смуги тут найменша
    _, n0 = Transformer.from_crs(4326, epsg, always_xy=True).transform(lon0, lat0)
    while north < n0 - 100_000:   # запас на квадрат: смуга і квадрат межують не по прямій
        north += 2_000_000
    lon, lat = Transformer.from_crs(epsg, 4326, always_xy=True).transform(east + scale / 2, north + scale / 2)
    return lon, lat, scale


def _num(s):
    return float(s.replace(",", "."))


def _cand(lon, lat, fmt, source, note, confidence):
    return {"lon": round(lon, 7), "lat": round(lat, 7), "format": fmt, "source_crs": source, "note": note, "confidence": confidence}


def _in_ua(lon, lat):
    return UA_BBOX[0] <= lon <= UA_BBOX[2] and UA_BBOX[1] <= lat <= UA_BBOX[3]


def _angular(vals, axes, fmt):
    if "lat" in axes or "lon" in axes:
        if axes[0] == axes[1]:
            return []
        lat, lon = vals if (axes[0] == "lat" or axes[1] == "lon") else vals[::-1]
        ok = abs(lat) <= 90 and abs(lon) <= 180
        return [_cand(lon, lat, fmt, "WGS84", "порядок задано позначками широти/довготи", 0.95)] if ok else []
    orders = [(lat, lon, name) for lat, lon, name in ((vals[0], vals[1], "широта, довгота"), (vals[1], vals[0], "довгота, широта"))
              if abs(lat) <= 90 and abs(lon) <= 180]
    ua = [o for o in orders if _in_ua(o[1], o[0])]
    if ua:
        lat, lon, name = ua[0]
        return [_cand(lon, lat, fmt, "WGS84", f"порядок «{name}» визначено за межами України", 0.9)]
    return [_cand(lon, lat, fmt, "WGS84", f"поза Україною порядок неоднозначний; прочитано як «{name}»", 0.5 - 0.1 * i)
            for i, (lat, lon, name) in enumerate(orders)]


def _gk(vals, labels, crs):
    readings = []
    for i, (northing, easting) in enumerate((vals, vals[::-1])):
        zone = int(easting // 1e6)
        if 4 <= zone <= 7 and abs(easting - zone * 1e6 - 5e5) <= 3e5 and 4.8e6 <= northing <= 5.9e6:
            # geodetic convention: X = northing, Y = easting; unlabelled numbers are assumed to come X first
            lab = (labels[i], labels[1 - i])
            agrees = lab == ("x", "y") or (lab != ("y", "x") and i == 0)
            readings.append((northing, easting, zone, agrees))
    out = []
    for northing, easting, zone, agrees in readings:
        order = 1.0 if len(readings) == 1 else 0.6 if agrees else 0.4
        for key in ([crs] if crs in GK else list(GK)):
            name, base = GK[key]
            lon, lat = Transformer.from_crs(base + zone, 4326, always_xy=True).transform(easting, northing)
            note = f"Гаусс-Крюгер, зона {zone}: X={northing:.0f} (північ), Y={easting:.0f} (схід)"
            if crs not in GK:
                note += "; систему не вказано — UCS-2000 і СК-42 розходяться на ~5 м"
            if len(readings) > 1:
                note += "; обидва числа схожі і на X, і на Y — уточніть порядок"
            base_conf = 0.95 if crs in GK else 0.6 if key == "ucs2000" else 0.4
            out.append(_cand(lon, lat, "gk", name, note, round(base_conf * order, 2)))
    return sorted(out, key=lambda c: -c["confidence"])


def parse_coords(text, crs=None):
    if crs is not None and crs not in CRS_HINTS:
        raise ValueError(f"невідома система координат {crs!r}; доступні: {', '.join(CRS_HINTS)}")
    text = (text or "").strip()
    m = _MGRS.fullmatch(text)
    if m:
        lon, lat, scale = _mgrs(m)
        return [_cand(lon, lat, "mgrs", f"MGRS (WGS84 / UTM {m[1]})", f"MGRS, точність {scale} м (центр квадрата)", 0.95)]
    m = _UTM.fullmatch(text)
    if m:
        zone, band = int(m[1]), (m[2] or "N").upper()
        if not 1 <= zone <= 60:
            return []
        # shortcut: the letter is read as an MGRS latitude band (C..M south, N..X north), not as an N/S hemisphere flag
        epsg = (32600 if band >= "N" else 32700) + zone
        lon, lat = Transformer.from_crs(epsg, 4326, always_xy=True).transform(_num(m[3]), _num(m[4]))
        return [_cand(lon, lat, "utm", f"WGS84 / UTM {zone}{'N' if band >= 'N' else 'S'}", f"UTM зона {zone}{band}", 0.95)]
    m = _PAIR.fullmatch(text)
    if not m:
        return []
    vals, axes, labels = [], [], []
    for i in ("1", "2"):
        tag = re.sub(r"[.\s]", "", (m["pre" + i] or m["post" + i] or "").lower()) or None
        axis, sign = _AXIS.get(tag, (None, 1))
        v = abs(_num(m["d" + i])) + _num(m["m" + i] or "0") / 60 + _num(m["s" + i] or "0") / 3600
        v *= -sign if m["d" + i].startswith("-") else sign
        vals.append(v), axes.append(axis), labels.append(tag)
    has_deg = bool(m["deg1"] or m["deg2"])
    if not has_deg and "lat" not in axes and "lon" not in axes and min(vals) >= 1e5:
        return [] if crs in ("wgs84", "utm") else _gk(vals, labels, crs)
    return _angular(vals, axes, "dms" if m["m1"] or m["s1"] or m["m2"] or m["s2"] else "dd")


def _dms(value, pos, neg):
    total = round(abs(value) * 3600, 2)
    return f"{int(total // 3600)}°{int(total % 3600 // 60):02d}'{total % 60:05.2f}\"{pos if value >= 0 else neg}"


def format_coords(lon, lat):
    zone = int((lon + 180) // 6) % 60 + 1  # shortcut: plain 6° zones, no Norway/Svalbard exceptions
    band = UTM_BANDS[min(max(int((lat + 80) // 8), 0), 19)]
    e, n = Transformer.from_crs(4326, (32600 if lat >= 0 else 32700) + zone, always_xy=True).transform(lon, lat)
    gk_zone = int(lon // 6) + 1
    ucs = None
    if 4 <= gk_zone <= 7:
        y, x = Transformer.from_crs(4326, GK["ucs2000"][1] + gk_zone, always_xy=True).transform(lon, lat)
        ucs = f"X={x:.0f} Y={y:.0f}"
    return {"dd": f"{lat:.5f}, {lon:.5f}", "dms": f"{_dms(lat, 'N', 'S')} {_dms(lon, 'E', 'W')}",
            "utm": f"{zone}{band} {e:.0f} {n:.0f}", "ucs2000": ucs}


def grid_convergence_deg(lon, lat):
    """Gauss-Kruger meridian convergence of the 6° zone containing lon (negative west of the central meridian, northern hemisphere)."""
    lon0 = int(lon // 6) * 6 + 3
    return Proj(f"+proj=tmerc +lat_0=0 +lon_0={lon0} +ellps=krass").get_factors(lon, lat).meridian_convergence


def to_true_azimuth(value, kind="true", unit="deg", lon=None, lat=None, declination_deg=None):
    if unit not in ("deg", "mil6000"):
        raise ValueError(f"невідома одиниця {unit!r}; доступні: deg, mil6000")
    deg = value * 0.06 if unit == "mil6000" else value
    if kind == "grid":
        if lon is None or lat is None:
            raise ValueError("для дирекційного кута потрібна точка (lon, lat), щоб обчислити зближення меридіанів")
        # sign: PROJ's convergence is the true azimuth of grid north, so true = grid + convergence as-is
        deg += grid_convergence_deg(lon, lat)
    elif kind == "magnetic":
        if declination_deg is None:
            raise ValueError("для магнітного азимута потрібне магнітне схилення declination_deg (східне — додатне)")
        deg += declination_deg
    elif kind != "true":
        raise ValueError(f"невідомий тип азимута {kind!r}; доступні: true, grid, magnetic")
    return deg % 360
