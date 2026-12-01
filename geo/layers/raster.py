"""Читання растрового шару району вікном під запит.

read() збирає вікно з усіх тайлів шару, що перетинають bbox, на регулярну сітку lon/lat. Якщо вікно завелике,
крок збільшується так, щоб клітин було не більше max_cells (Window.dx_m / dy_m показують фактичний крок).
like= вирівнює результат на сітку іншого вікна — так шари різної роздільності зводяться клітина в клітину.
Дані завжди float32, nodata → NaN.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.transform import Affine
from rasterio.warp import reproject
from shapely.geometry import mapping
from .region import Region

M_PER_DEG_LAT = 110_574.0
DEFAULT_MAX_CELLS = 4_000_000
_BOUNDS: dict[str, tuple] = {}


def m_per_deg_lon(lat: float) -> float:
    return 111_320.0 * math.cos(math.radians(lat))


@dataclass
class Window:
    data: np.ndarray     # float32 (rows, cols), NaN = немає даних
    lon0: float          # західний край
    lat0: float          # північний край
    dlon: float          # крок, градуси (>0)
    dlat: float          # крок, градуси (>0); рядки з півночі на південь
    layer: str = ""

    @property
    def shape(self):
        return self.data.shape

    @property
    def bounds(self):
        r, c = self.data.shape
        return (self.lon0, self.lat0 - r * self.dlat, self.lon0 + c * self.dlon, self.lat0)

    @property
    def transform(self) -> Affine:
        return Affine(self.dlon, 0, self.lon0, 0, -self.dlat, self.lat0)

    @property
    def dx_m(self) -> float:
        b = self.bounds
        return self.dlon * m_per_deg_lon((b[1] + b[3]) / 2)

    @property
    def dy_m(self) -> float:
        return self.dlat * M_PER_DEG_LAT

    @property
    def cell_area_m2(self) -> float:
        return self.dx_m * self.dy_m

    def lonlat_to_rc(self, lon, lat):
        """Дробові (row, col) відносно центрів клітин."""
        return (self.lat0 - np.asarray(lat, float)) / self.dlat - 0.5, (np.asarray(lon, float) - self.lon0) / self.dlon - 0.5

    def rc_to_lonlat(self, r, c):
        return self.lon0 + (np.asarray(c) + 0.5) * self.dlon, self.lat0 - (np.asarray(r) + 0.5) * self.dlat

    def sample(self, lon, lat):
        """Найближча клітина; поза вікном → NaN."""
        r, c = self.lonlat_to_rc(lon, lat)
        ri, ci = np.rint(r).astype(int), np.rint(c).astype(int)
        ok = (ri >= 0) & (ri < self.shape[0]) & (ci >= 0) & (ci < self.shape[1])
        out = np.full(np.shape(ri), np.nan, np.float32)
        out[ok] = self.data[ri[ok], ci[ok]]
        return out

    def mask(self, geom) -> np.ndarray:
        """bool (rows, cols): клітини, центр яких усередині полігону (для лінії/точки — клітини, яких вона торкається)."""
        polygonal = geom.geom_type in ("Polygon", "MultiPolygon")
        return geometry_mask([mapping(geom)], out_shape=self.shape, transform=self.transform, invert=True, all_touched=not polygonal)


def _file_bounds(path: str) -> tuple:
    if path not in _BOUNDS:
        with rasterio.open(path) as s:
            _BOUNDS[path] = tuple(s.bounds)
    return _BOUNDS[path]


def _grid_for(bbox, res_deg: tuple[float, float], max_cells: int):
    lon_min, lat_min, lon_max, lat_max = bbox
    dlon, dlat = res_deg
    cols, rows = max(1, math.ceil((lon_max - lon_min) / dlon)), max(1, math.ceil((lat_max - lat_min) / dlat))
    if rows * cols > max_cells:
        k = math.sqrt(rows * cols / max_cells)
        dlon, dlat = dlon * k, dlat * k
        cols, rows = max(1, math.ceil((lon_max - lon_min) / dlon)), max(1, math.ceil((lat_max - lat_min) / dlat))
    return rows, cols, dlon, dlat


def read(region: Region, layer: str, bbox, like: Window | None = None, max_cells: int = DEFAULT_MAX_CELLS,
         resampling: str = "nearest") -> Window:
    """bbox = (lon_min, lat_min, lon_max, lat_max). resampling: nearest (класи) | bilinear | average."""
    region.spec(layer)
    files = [p for p in region.files(layer) if _intersects(_file_bounds(p), like.bounds if like else bbox)]
    if like is not None:
        rows, cols = like.shape
        lon0, lat0, dlon, dlat = like.lon0, like.lat0, like.dlon, like.dlat
    else:
        with rasterio.open(region.files(layer)[0]) as s:
            native = (abs(s.transform.a), abs(s.transform.e))
        rows, cols, dlon, dlat = _grid_for(bbox, native, max_cells)
        lon0, lat0 = bbox[0], bbox[3]
    dst = np.full((rows, cols), np.nan, np.float32)
    dst_tr = Affine(dlon, 0, lon0, 0, -dlat, lat0)
    rs = getattr(Resampling, resampling)
    for p in files:
        with rasterio.open(p) as s:
            part = np.full((rows, cols), np.nan, np.float32)
            reproject(rasterio.band(s, 1), part, src_transform=s.transform, src_crs=s.crs, src_nodata=s.nodata,
                      dst_transform=dst_tr, dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=rs)
            fill = np.isnan(dst) & ~np.isnan(part)
            dst[fill] = part[fill]
    return Window(dst, lon0, lat0, dlon, dlat, layer)


def read_geom(region: Region, layer: str, geom, pad_m: float = 0.0, **kw) -> Window:
    """Вікно, що охоплює геометрію (+ pad_m метрів)."""
    b = geom.bounds
    lat = (b[1] + b[3]) / 2
    pl, pt = pad_m / m_per_deg_lon(lat), pad_m / M_PER_DEG_LAT
    return read(region, layer, (b[0] - pl, b[1] - pt, b[2] + pl, b[3] + pt), **kw)


def sample(region: Region, layer: str, lon, lat) -> np.ndarray:
    """Значення шару в точках (найближча клітина нативного растра); поза шаром → NaN."""
    lon, lat = np.atleast_1d(np.asarray(lon, float)), np.atleast_1d(np.asarray(lat, float))
    out = np.full(lon.shape, np.nan, np.float32)
    region.spec(layer)
    for p in region.files(layer):
        b = _file_bounds(p)
        sel = (lon >= b[0]) & (lon < b[2]) & (lat > b[1]) & (lat <= b[3]) & np.isnan(out)
        if sel.any():
            with rasterio.open(p) as s:
                v = np.array([x[0] for x in s.sample(zip(lon[sel], lat[sel]))], np.float32)
                if s.nodata is not None:
                    v[v == s.nodata] = np.nan
            out[sel] = v
    return out


def slope_pct(win: Window) -> np.ndarray:
    """Схил, % (100 = 45°), з вікна висот."""
    gy, gx = np.gradient(win.data.astype(np.float64), win.dy_m, win.dx_m)
    return (np.hypot(gx, gy) * 100).astype(np.float32)


def aspect_deg(win: Window) -> np.ndarray:
    """Експозиція схилу: куди схил спадає, істинний азимут 0–360 (0 = північ)."""
    gy, gx = np.gradient(win.data.astype(np.float64), win.dy_m, win.dx_m)
    # рядки йдуть на південь, тож -gy — зростання на північ; спад — протилежний градієнту напрям
    return ((np.degrees(np.arctan2(-gx, gy)) + 360) % 360).astype(np.float32)


def _intersects(a, b) -> bool:
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]
