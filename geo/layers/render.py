"""Кольорові PNG шарів для карти в браузері.
geo/api.py віддає їх як GET /api/geo/raster/{layer}.png?bbox=lon_min,lat_min,lon_max,lat_max&w=..&h=.."""
from __future__ import annotations
import functools
import math
import struct
import zlib
import numpy as np
from . import raster
from .cover import CLASSES, COLORS
from .landform import SLOPE_CLASSES
from .region import Region

RENDERABLE = ("cover", "canopy", "slope", "water_seasonality", "forest_loss", "soil_clay")   # slope рахується з dem
MAX_PX = 2048
LOSS_RECENT = 21   # forest_loss = рік − 2000; з 2021 — після зйомки покриву WorldCover

TITLES = {"cover": "Покрив землі", "canopy": "Висота рослинності", "slope": "Крутизна схилів",
          "water_seasonality": "Вода за сезонністю", "forest_loss": "Втрати лісу", "soil_clay": "Глина в ґрунті, 0–30 см"}
SLOPE_COLORS = ["#ffffcc", "#fed976", "#fd8d3c", "#e31a1c", "#800026"]
RAMPS = {"canopy": ([2, 10, 20, 30], ["#d9f0a3", "#78c679", "#238443", "#004529"], "м"),
         "soil_clay": ([0, 20, 40, 60], ["#fff7bc", "#fec44f", "#ec7014", "#8c2d04"], "%")}
WATER = [("постійна (12 місяців)", "#08306b"), ("сезонна (1–11 місяців)", "#6baed6")]
LOSS = [(f"втрата {2000 + LOSS_RECENT} і пізніше", "#e31a1c"), (f"втрата 2001–{1999 + LOSS_RECENT}", "#fdae6b")]


def _rgb(hex_: str):
    return tuple(int(hex_[i:i + 2], 16) for i in (1, 3, 5))


def _source_layer(layer: str) -> str:
    return "dem" if layer == "slope" else layer


def _mercator_rows(lat_min: float, lat_max: float, h: int) -> np.ndarray:
    """Широти центрів h рядків, рівномірних у Web Mercator y (так MapLibre розтягує image source)."""
    y = lambda lat: math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))
    ys = y(lat_max) + (np.arange(h) + 0.5) / h * (y(lat_min) - y(lat_max))
    return np.degrees(2 * np.arctan(np.exp(ys)) - math.pi / 2)


def _paint(layer: str, v: np.ndarray) -> np.ndarray:
    rgba = np.zeros(v.shape + (4,), np.uint8)
    ok = ~np.isnan(v)

    def put(m, color):
        rgba[m] = (*_rgb(color), 255)

    if layer == "cover":
        for code, color in COLORS.items():
            put(ok & (v == code), color)
    elif layer == "slope":
        for (lo, _, _), color in zip(SLOPE_CLASSES, SLOPE_COLORS):
            put(ok & (v >= lo), color)   # класи за зростанням: кожен наступний перефарбовує крутіші
    elif layer == "water_seasonality":
        put(ok & (v >= 12), WATER[0][1])
        put(ok & (v >= 1) & (v < 12), WATER[1][1])
    elif layer == "forest_loss":
        put(ok & (v >= LOSS_RECENT), LOSS[0][1])
        put(ok & (v >= 1) & (v < LOSS_RECENT), LOSS[1][1])
    else:
        stops, colors, _ = RAMPS[layer]
        m = ok & (v >= stops[0]) if layer == "canopy" else ok   # рослинність нижче 2 м — прозоро
        cols = np.array([_rgb(c) for c in colors], float)
        for ch in range(3):
            rgba[..., ch][m] = np.interp(v[m], stops, cols[:, ch]).astype(np.uint8)
        rgba[..., 3][m] = 255
    return rgba


def _encode(rgba: np.ndarray) -> bytes:
    h, w = rgba.shape[:2]
    raw = np.empty((h, w * 4 + 1), np.uint8)
    raw[:, 0] = 0   # фільтр None для кожного рядка
    raw[:, 1:] = rgba.reshape(h, w * 4)
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw.tobytes(), 3)) + chunk(b"IEND", b""))


def png(region: Region, layer: str, bbox, width: int, height: int) -> bytes:
    """RGBA PNG розміром width×height для bbox (EPSG:4326, рядки з півночі на південь); прозоре там, де немає даних.
    Рядки рівномірні в Web Mercator y: image source MapLibre з кутами bbox лягає без зсуву."""
    if layer not in RENDERABLE:
        raise ValueError(f"шар «{layer}» не малюється; доступні: {', '.join(RENDERABLE)}")
    w, h = int(width), int(height)
    lon_min, lat_min, lon_max, lat_max = (float(x) for x in bbox)
    if not (0 < w <= MAX_PX and 0 < h <= MAX_PX) or not (lon_max > lon_min and lat_max > lat_min):
        raise ValueError(f"неправильний розмір {w}×{h} (до {MAX_PX}) або рамка {list(bbox)}")
    src = _source_layer(layer)
    region.spec(src)
    win = _mercator_read(region, src, (lon_min, lat_min, lon_max, lat_max), w, h,
                         "nearest" if layer in ("cover", "forest_loss", "water_seasonality") else "bilinear")
    v = raster.slope_pct(win) if layer == "slope" else win.data
    return _encode(_paint(layer, _mercator_pick(win, v)))


def _mercator_read(region: Region, layer: str, bbox, w: int, h: int, resampling: str) -> raster.Window:
    lon_min, lat_min, lon_max, lat_max = bbox
    grid = raster.Window(np.empty((h, w), np.float32), lon_min, lat_max, (lon_max - lon_min) / w, (lat_max - lat_min) / h)
    return raster.read(region, layer, bbox, like=grid, resampling=resampling)


def _mercator_pick(win: raster.Window, v: np.ndarray) -> np.ndarray:
    """Рядки рівномірної lon/lat сітки → рядки, рівномірні в Web Mercator y."""
    h = v.shape[0]
    lat_min, lat_max = win.bounds[1], win.bounds[3]
    return v[np.clip(((lat_max - _mercator_rows(lat_min, lat_max, h)) / win.dlat).astype(int), 0, h - 1)]


def tile_bbox(z: int, x: int, y: int) -> tuple:
    """Рамка тайла Web Mercator z/x/y у градусах (lon_min, lat_min, lon_max, lat_max)."""
    n = 2 ** z
    lat = lambda t: math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * t / n))))
    return (x / n * 360 - 180, lat(y + 1), (x + 1) / n * 360 - 180, lat(y))


# приглушена палітра покриву для підкладки карти (WorldCover-класи; рілля майже зливається з фоном #ebe9e2)
BASE_COLORS = {10: "#bcd0a8", 20: "#d3d6b3", 30: "#e3e6c9", 40: "#efebdd", 50: "#d8cec6", 60: "#e0dbd0", 80: "#a9c6dc", 90: "#c6dad0"}


def base_tile(region: Region, z: int, x: int, y: int) -> bytes:
    """PNG 256×256 тайла Web Mercator z/x/y: покрив приглушеною палітрою BASE_COLORS, поза даними — прозоро."""
    n = 2 ** z
    if not (0 <= x < n and 0 <= y < n):
        raise ValueError(f"тайла {z}/{x}/{y} не існує")
    region.spec("cover")
    win = _mercator_read(region, "cover", tile_bbox(z, x, y), 256, 256, "nearest")
    v = _mercator_pick(win, win.data)
    rgba = np.zeros(v.shape + (4,), np.uint8)
    for code, color in BASE_COLORS.items():
        rgba[v == code] = (*_rgb(color), 255)
    return _encode(rgba)


@functools.lru_cache(maxsize=256)
def terrarium_tile(region: Region, z: int, x: int, y: int) -> bytes:
    """PNG 256×256 висот dem у кодуванні terrarium (h = R·256 + G + B/256 − 32768); поза даними — 0 м."""
    n = 2 ** z
    if not (0 <= x < n and 0 <= y < n):
        raise ValueError(f"тайла {z}/{x}/{y} не існує")
    win = _mercator_read(region, "dem", tile_bbox(z, x, y), 256, 256, "bilinear")   # read() пропускає файли поза тайлом
    v = np.nan_to_num(_mercator_pick(win, win.data), nan=0.0).astype(np.float64) + 32768.0
    rgba = np.empty((256, 256, 4), np.uint8)
    rgba[..., 0] = (v // 256).clip(0, 255)
    rgba[..., 1] = np.floor(v) % 256
    rgba[..., 2] = ((v - np.floor(v)) * 256).clip(0, 255)
    rgba[..., 3] = 255   # why: MapLibre декодує RGB і прозорих пікселів — тож «немає даних» = 0 м, а не провал
    return _encode(rgba)


def legend(region: Region, layer: str) -> dict:
    """{"layer","title","source","year","items": [{"label","color"}] — для класів; або {"ramp": [{"value","color"}], "units"} — для неперервних}"""
    if layer not in RENDERABLE:
        raise ValueError(f"шар «{layer}» не малюється; доступні: {', '.join(RENDERABLE)}")
    s = region.source(_source_layer(layer))
    out = {"layer": layer, "title": TITLES[layer], "source": s["source"], "year": s["year"]}
    if layer == "cover":
        out["items"] = [{"label": CLASSES[c], "color": col} for c, col in COLORS.items() if c not in (70, 95, 100)]   # сніг, мангри, мохи — не наш край
    elif layer == "slope":
        out["items"] = [{"label": f"{lo}–{hi} % · {name}" if hi else f"> {lo} % · {name}", "color": col}
                        for (lo, hi, name), col in zip(SLOPE_CLASSES, SLOPE_COLORS)]
    elif layer == "water_seasonality":
        out["items"] = [{"label": l, "color": c} for l, c in WATER]
    elif layer == "forest_loss":
        out["items"] = [{"label": l, "color": c} for l, c in LOSS]
    else:
        stops, colors, units = RAMPS[layer]
        out.update(ramp=[{"value": v, "color": c} for v, c in zip(stops, colors)], units=units)
    return out
