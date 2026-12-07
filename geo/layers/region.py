"""Район = тека з region.json.

region.json:
{
  "name": "sample",                      # коротке ім'я (латиниця)
  "title": "Приклад району",             # для людини
  "bbox": [31, 46, 39, 53],              # lon_min, lat_min, lon_max, lat_max
  "tiles": [[31, 46], [37, 48], ...],    # SW-кути тайлів 1°, де є дані; відсутнє поле = увесь bbox
  "layers": {
    "<layer>": {
      "kind": "raster" | "vector",
      "files": "cover/*.tif",            # glob відносно теки району
      "source": "ESA WorldCover v200", "year": "2021", "license": "CC BY 4.0",
      "res_m": 10,                       # лише raster
      "units": "m",                      # необов'язково
      "classes": {"10": "ліс", ...}      # необов'язково, для класових растрів
    }
  }
}

Стандартні імена шарів (модулі звертаються саме до них):
  raster: dem (м, модель поверхні), cover (класи WorldCover), canopy (висота рослинності, м),
          water_seasonality (місяців із водою, 0–12), forest_loss (рік втрати − 2000, 0 = без втрати),
          soil_clay, soil_sand, soil_silt (%, шар 0–30 см)
  vector (Parquet, див. vector.py): roads, rail, power, water, landuse, buildings, places

Растри: GeoTIFF, EPSG:4326, nodata записаний у файлі, будь-яке розбиття на тайли.
"""
from __future__ import annotations
import functools
import glob
import json
import os
import threading

ENV_DIR = "GEO_REGION_DIR"


class LayerMissing(ValueError):
    pass


class OutsideRegion(ValueError):
    pass


class NoRegion(LayerMissing):
    """Район не підключено взагалі (код помилки no_region)."""


class Region:
    def __init__(self, root: str):
        self.root = os.path.abspath(root)
        with open(os.path.join(self.root, "region.json"), encoding="utf-8") as f:
            self.meta = json.load(f)
        self.name: str = self.meta.get("name") or os.path.basename(self.root)
        self.title: str = self.meta.get("title") or self.name
        self.bbox: tuple = tuple(float(v) for v in self.meta["bbox"])
        tiles = self.meta.get("tiles")
        self.tiles = {(int(a), int(b)) for a, b in tiles} if tiles else None
        self._lock = threading.Lock()
        self._files: dict[str, list[str]] = {}

    # ---------- шари ----------

    def spec(self, layer: str) -> dict:
        s = (self.meta.get("layers") or {}).get(layer)
        if not s or not self.files(layer):
            have = ", ".join(self.present()) or "—"
            raise LayerMissing(f"шар «{layer}» не підключено в районі «{self.title}»; підключені: {have}")
        return s

    def has(self, layer: str) -> bool:
        return bool((self.meta.get("layers") or {}).get(layer)) and bool(self.files(layer))

    def files(self, layer: str) -> list[str]:
        with self._lock:
            if layer not in self._files:
                s = (self.meta.get("layers") or {}).get(layer) or {}
                pat = s.get("files")
                self._files[layer] = sorted(glob.glob(os.path.join(self.root, pat))) if pat else []
            return self._files[layer]

    def present(self) -> list[str]:
        return [n for n in (self.meta.get("layers") or {}) if self.has(n)]

    def source(self, layer: str) -> dict:
        """Короткий підпис джерела для відповіді: {"layer","source","year"}."""
        s = (self.meta.get("layers") or {}).get(layer) or {}
        return {"layer": layer, "source": s.get("source"), "year": s.get("year")}

    def info(self) -> dict:
        layers = []
        for n, s in (self.meta.get("layers") or {}).items():
            layers.append({"name": n, "kind": s.get("kind"), "source": s.get("source"), "year": s.get("year"),
                           "res_m": s.get("res_m"), "license": s.get("license"), "present": self.has(n)})
        return {"name": self.name, "title": self.title, "bbox": list(self.bbox),
                "tiles": sorted(self.tiles) if self.tiles else None, "layers": layers}

    # ---------- охоплення ----------

    def covers(self, lon: float, lat: float) -> bool:
        b = self.bbox
        if not (b[0] <= lon <= b[2] and b[1] <= lat <= b[3]):
            return False
        return self.tiles is None or (int(lon // 1), int(lat // 1)) in self.tiles

    def check(self, lon: float, lat: float) -> None:
        if not self.covers(lon, lat):
            raise OutsideRegion(f"точка ({lon:.5f}, {lat:.5f}) поза районом «{self.title}» (рамка {list(self.bbox)}"
                                + (f", тайлів 1°: {len(self.tiles)}" if self.tiles else "") + ")")


@functools.cache
def _load(root: str) -> Region:
    return Region(root)


def current() -> Region | None:
    """Район із GEO_REGION_DIR; None, якщо не задано (модуль працює без шарів місцевості)."""
    root = os.environ.get(ENV_DIR)
    if not root:
        return None
    if not os.path.isabs(root):
        root = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), root)
    return _load(os.path.abspath(root)) if os.path.isfile(os.path.join(root, "region.json")) else None


def require() -> Region:
    r = current()
    if r is None:
        raise NoRegion(f"район не підключено: задайте {ENV_DIR} — теку з region.json")
    return r
