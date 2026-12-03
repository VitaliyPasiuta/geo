# geo — геомодуль для LLM-агентів

Детерміновані геопросторові інструменти, які агент викликає замість того, щоб рахувати сам:
місця й координати, об'єкти на сцені (точки, лінії, зони), відношення між ними, набори даних
(Parquet / CSV) і шари місцевості району — покрив, рельєф, вода, ґрунти, дороги, видимість.

Модель передає назви, id і параметри; назад отримує числа, короткий текст та id —
без координатних масивів і рядків даних.

## Встановлення

```sh
pip install -e ".[server,agent]"
```

`server` — FastAPI-роутер і MCP-сервер, `agent` — вбудований цикл запитів до моделі. Без них лишається ядро на Python.

В інший проєкт — з репозиторію, закріпивши версію:

```sh
pip install "geomodule[server] @ git+https://github.com/VitaliyPasiuta/geo@v0.3.0"
```

## Три способи підключення

**Python**

```python
from geo.service import GeoService

geo = GeoService()
zone = geo.call("shape", {"kind": "circle", "center": [37.47, 48.82], "radius_m": 1000})
geo.call("terrain", {"target": zone["id"], "aspects": ["cover", "relief"]})
```

**MCP** — для будь-якого клієнта з підтримкою MCP:

```sh
geo-mcp              # stdio
geo-mcp --http 8011  # streamable HTTP, http://127.0.0.1:8011/mcp
```

**HTTP** — у власному FastAPI-застосунку:

```python
from geo.api import router
app.include_router(router)   # /api/geo/*
```

Якщо задано `GEO_API_URL`, MCP-сервер не тримає власного стану, а звертається до цього HTTP-сервера.

## Інструменти

`info`, `locate`, `shape`, `derive`, `combine`, `relate`, `find`, `collect`, `pick`, `remove`, `describe`, `show`,
`load`, `aggregate`, `terrain`, `select`, `features`, `visibility`, `sightline`, `profile`, `route`.
У MCP вони мають префікс `geo_`; описи й схеми — у `geo/mcp_server.py`.

## Дані

Модуль працює і без даних (сцена, геометрія, набори даних); решту вмикають змінні середовища.
Задавайте абсолютні шляхи: відносні рахуються від теки, де лежить пакет.

| Змінна | Що це |
|---|---|
| `GEO_REGION_DIR` | Район: тека з `region.json` і шарами (формат — у `geo/layers/region.py`) |
| `OSM_DIR` | Легкі шари в пам'яті: `roads.geojson`, `water.geojson`, `places.geojson` |
| `GAZ_DIR` | Довідник назв: `places.json`, `adm1.geojson` |
| `GEO_LOAD_DIR` | Єдина тека, з якої інструмент `load` читає файли; без змінної — домашня тека користувача |

У репозиторії є малий приклад: `data/regions/novoselivka` (12 × 11 км), `data/osm`, `data/gazetteer`.
Свій район збирає `scripts/fetch_region.py`.

## Тести

```sh
python -m unittest discover -s tests -p "test_*.py"
```

Тести будують синтетичний район самі й мережі не потребують.

## Джерела даних прикладу

- Рельєф — Copernicus DEM GLO-30; покрив — ESA WorldCover 2021 (CC BY 4.0); висота рослинності — ETH Global Canopy Height 2020 (CC BY 4.0).
- Дороги, вода, населені пункти — © учасники OpenStreetMap (ODbL).
- Межі областей — geoBoundaries / OpenStreetMap (ODbL); назви населених пунктів — GeoNames (CC BY 4.0).

Повний перелік із ліцензіями кожного шару — у `region.json` району.

## Ліцензія

Код — MIT, див. `LICENSE`. Дані прикладу лишаються під ліцензіями своїх джерел, переліченими вище.
