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
pip install "geomodule[server] @ git+https://github.com/VitaliyPasiuta/geo@v0.6.0"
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

## Кілька агентів на одному сервері

- **Сеанси.** У кожного сеансу своя сцена: об'єкти, посилання, відображення, журнал кроків. Довідник, шари району й
  набори даних спільні. Python — `geo.call(tool, params, session="a")` або `geo.session("a")`; HTTP — `?session=a`;
  MCP по HTTP — кожен MCP-сеанс окремо сам; MCP у stdio — `GEO_SESSION`. Без сеансу — одна спільна сцена.
  У пам'яті до 64 сеансів, найдавніший витісняється. Сеанс розділяє сцени, але не захищає їх — для цього токен.
- **Коди помилок.** Відповідь з `error` має поле `code`: `ambiguous`, `not_found`, `outside_region`, `layer_missing`,
  `no_region`, `bad_params`, `unknown_tool`, `internal`; MCP через `GEO_API_URL` додає `unavailable` і `unauthorized`.
- **Обмін геометрією.** `add` кладе на сцену GeoJSON (геометрію, Feature, FeatureCollection) або файл із `GEO_LOAD_DIR`;
  `export` віддає об'єкти як GeoJSON у відповідь (до 5000 вершин, далі `simplify_m`) або у файл у `GEO_LOAD_DIR`.
- **Токен.** Із `GEO_TOKEN` роутер `/api/geo/*` і MCP по HTTP вимагають `Authorization: Bearer <токен>` (або HTTP Basic
  з токеном як паролем — так браузер сам надсилає його для тайлів карти). MCP через `GEO_API_URL` додає токен сам.
  `geo-mcp --http` на адресі, відмінній від `127.0.0.1`, без токена не запускається.
- **Питання словами.** `geo_ask` у MCP і `POST /api/geo/ask` віддають питання вбудованому агентові: відповідь, id об'єктів,
  які він лишив на сцені сеансу, і модель. Модель і ключ — сервера (без них помилка `no_model`). Споживач, що сам рахує
  ліміти чи ключі, має закрити цей маршрут у себе.

## Інструменти

`info`, `locate`, `shape`, `derive`, `combine`, `relate`, `find`, `collect`, `pick`, `remove`, `describe`, `show`,
`load`, `aggregate`, `terrain`, `select`, `features`, `visibility`, `sightline`, `profile`, `route`, `add`, `export`;
у MCP ще `geo_ask` (див. нижче).

Можливості, які легко пропустити:

- `route` — через проміжні місця (`via`) і в обхід зон (`avoid`, id полігонів).
- `shape` sector і `derive` offset приймають дирекційний кут і магнітний азимут (`azimuth_kind`) та тисячні (`azimuth_unit`).
- `select` — ще висота над рівнем моря (`elev_min_m`, `elev_max_m`) й експозиція схилів (`aspect`).
- `find` без зони шукає шар по всьому району, але лише за назвою (`where` з `name`).
- `locate` розбирає й MGRS. Посилання на відрізок лінії: `ln5@1200-3400`.
У MCP вони мають префікс `geo_`; описи й схеми — у `geo/mcp_server.py`.

## Дані

Модуль працює і без даних (сцена, геометрія, набори даних); решту вмикають змінні середовища.
Задавайте абсолютні шляхи: відносні рахуються від теки, де лежить пакет.

| Змінна | Що це |
|---|---|
| `GEO_REGION_DIR` | Район: тека з `region.json` і шарами (формат — у `geo/layers/region.py`) |
| `OSM_DIR` | Легкі шари в пам'яті: `roads.geojson`, `water.geojson`, `places.geojson` |
| `GAZ_DIR` | Довідник назв: `places.json`, `adm1.geojson` |
| `GEO_LOAD_DIR` | Єдина тека для файлів: `load` і `add` читають звідси (відносні шляхи — від неї), `export` пише сюди; без змінної читати можна з домашньої теки, а писати — ніде |
| `GEO_TOKEN` | Токен доступу до HTTP-входів (див. вище); без нього входи відкриті — лише для локального запуску |
| `GEO_SESSION` | Сеанс MCP у stdio, якщо кілька клієнтів ходять на один сервер через `GEO_API_URL` |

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
