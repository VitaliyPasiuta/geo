"""Час у відображеннях: meta.time / where / complete, час у точках, кадр відображення за вікно часу, маршрут /view з t0 і t1."""
import datetime as dt
import io
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

import duckdb
import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

import geo.api as GA
from geo.service import AUTO_POINTS_MAX, GeoService
from geo.tables import Tables

BASE = int(dt.datetime(2026, 3, 1, tzinfo=dt.timezone.utc).timestamp())   # перший рядок наборів; далі — рядок на хвилину
H = 3600
N, BIG = 600, 6000
KIND_A = [{"column": "kind", "op": "eq", "value": "a"}]   # парні рядки


def ok(svc, tool, **params):
    out = svc.call(tool, params)
    assert "error" not in out, (tool, params, out)
    return out


class ViewTime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="geo-view-time-")
        cls.env = mock.patch.dict(os.environ, {"GEO_LOAD_DIR": cls.tmp})
        cls.env.start()
        con = duckdb.connect()
        row = "timestamp '2026-03-01' + to_minutes(i) t, ['a', 'b'][i % 2 + 1] kind"
        # ev: 20 рядів по 30 точок, ряд за пів години; big: понад AUTO_POINTS_MAX; plain: без часу
        con.execute(f"copy (select 37.0 + (i % 30) * 0.001 lon, 48.0 + (i // 30) * 0.001 lat, {row} from range({N}) r(i)) "
                    f"to '{cls.tmp}/ev.parquet' (format parquet)")
        con.execute(f"copy (select 37.0 + (i % 100) * 0.0005 lon, 48.0 + (i // 100) * 0.0005 lat, {row} from range({BIG}) r(i)) "
                    f"to '{cls.tmp}/big.parquet' (format parquet)")
        con.execute(f"copy (select 37.0 + i * 0.001 lon, 48.0 lat, i n from range(50) r(i)) to '{cls.tmp}/plain.parquet' (format parquet)")
        # days: час — дата, 10 рядків на добу 1…5 березня; temp: час у ts, а t — звичайна числова колонка
        con.execute(f"copy (select 37.0 + i * 0.001 lon, 48.0 lat, date '2026-03-01' + cast(i // 10 as integer) d from range(50) r(i)) "
                    f"to '{cls.tmp}/days.parquet' (format parquet)")
        con.execute(f"copy (select 37.0 + i * 0.001 lon, 48.0 lat, timestamp '2026-03-01' + to_hours(i) ts, 20.5 + i t from range(3) r(i)) "
                    f"to '{cls.tmp}/temp.parquet' (format parquet)")
        # mv: перша година — 100 точок біля 37.0° довготи, друга — 100 точок біля 37.5°
        con.execute(f"copy (select 37.0 + (i // 100) * 0.5 + (i % 10) * 0.001 lon, 48.0 + (i % 7) * 0.001 lat, "
                    f"timestamp '2026-03-01' + to_seconds(i * 36) t from range(200) r(i)) to '{cls.tmp}/mv.parquet' (format parquet)")
        # wide: 70 × 70 точок через ≈ 150 м (4900 клітинок по 100 м), рядок на хвилину
        con.execute(f"copy (select 37.0 + (i % 70) * 0.002 lon, 48.0 + (i // 70) * 0.0015 lat, timestamp '2026-03-01' + to_minutes(i) t "
                    f"from range(4900) r(i)) to '{cls.tmp}/wide.parquet' (format parquet)")
        cls.svc = GeoService()
        for name in ("ev", "big", "plain", "days", "temp", "mv", "wide"):
            ok(cls.svc, "load", path=f"{name}.parquet", name=name)
        GA._SVC = cls.svc
        app = FastAPI()
        app.include_router(GA.router)
        cls.c = TestClient(app)

    @classmethod
    def tearDownClass(cls):
        GA._SVC = None
        cls.env.stop()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def show(self, **p):
        return ok(self.svc, "show", **p)["views"][0]

    def body(self, v):
        return json.loads(self.svc.views[v["id"]]["body"])

    def frame(self, v, t0=None, t1=None):
        return json.loads(self.svc.render_view(v["id"], t0, t1)[0])

    def test_meta_time_where_complete(self):
        v = self.show(targets="ev")
        self.assertEqual((v["mode"], v["complete"], v["where"]), ("points", True, None))
        self.assertEqual(v["time"], {"column": "t", "tz": "UTC", "from": None, "to": None})
        self.assertEqual(self.svc.scene()["views"][-1]["time"], v["time"])
        # 03:00–04:00 за Києвом (у березні до переходу UTC+2) = 01:00–02:00 UTC; time_to включно → хвилини 60…120, з них парних 31
        w = self.show(targets="ev", where=KIND_A, time_from="2026-03-01T03:00:00", time_to="2026-03-01T04:00:00", tz="Europe/Kyiv")
        self.assertEqual((w["n"], w["where"]), (31, KIND_A))
        # time_to включно → «до» вікна [from, to) — наступна за ним мікросекунда
        self.assertEqual({**w["time"], "to": round(w["time"]["to"] * 10 ** 6)},
                         {"column": "t", "tz": "Europe/Kyiv", "from": BASE + H, "to": (BASE + 2 * H) * 10 ** 6 + 1})
        self.assertEqual([type(w["time"][k]) for k in ("from", "to")], [int, float])   # ціла секунда — завжди int
        self.assertEqual(self.frame(w, w["time"]["from"], w["time"]["to"])["n"], w["n"])   # власне вікно як кадр — ті самі рядки
        ts = [f["properties"]["t"] for f in self.body(w)["features"]]
        self.assertEqual((len(ts), min(ts), max(ts)), (31, BASE + H, BASE + 2 * H))
        # дата в time_to — уся доба пояса (до 22:00 UTC); час зі зсувом пояс не читає
        day = self.show(targets="ev", mode="grid", time_from="2026-03-01T01:00:00Z", time_to="2026-03-01", tz="Europe/Kyiv")
        self.assertEqual((day["n"], day["time"]["from"], day["time"]["to"]), (N - 60, BASE + H, BASE + 22 * H))
        self.assertEqual([type(day["time"][k]) for k in ("from", "to")], [int, int])
        self.assertNotIn("complete", day)
        self.assertIsNone(self.show(targets="plain")["time"])
        sampled = self.show(targets="big", mode="points")
        self.assertEqual((sampled["n"], sampled["complete"]), (BIG, False))
        self.assertLessEqual(len(self.body(sampled)["features"]), AUTO_POINTS_MAX)
        self.assertEqual(self.svc.call("show", {"targets": "ev", "tz": "Nowhere/City"})["code"], "bad_params")

    def test_date_column_window_ends_at_the_next_midnight(self):
        # час — дата: time_to з годиною закінчується наступною північчю; пояс меж не зсуває, тож і в meta він UTC
        v = self.show(targets="days", time_from="2026-03-02", time_to="2026-03-03T12:00:00", tz="Europe/Kyiv")
        self.assertEqual((v["n"], v["time"]), (20, {"column": "d", "tz": "UTC", "from": BASE + 86400, "to": BASE + 3 * 86400}))
        self.assertEqual(self.frame(v, v["time"]["from"], v["time"]["to"])["n"], 20)
        whole = self.show(targets="days", time_to="2026-03-03")
        self.assertEqual((whole["n"], whole["time"]["to"]), (30, BASE + 3 * 86400))

    def test_bounds_with_offset_and_fraction_in_every_tool(self):
        # 03:00:00 … 03:59:59.999999 за +02:00 = хвилини 60…119 набору (UTC); межі зі зсувом пояс tz не читає
        f = dict(time_from="2026-03-01T03:00:00+02:00", time_to="2026-03-01T03:59:59.999999+02:00", tz="America/New_York")
        both = [{"name": k, "where": [{"column": "kind", "op": "eq", "value": k}]} for k in "ab"]
        self.assertEqual(ok(self.svc, "find", source="ev", **f)["count"], 60)
        self.assertEqual(ok(self.svc, "aggregate", source="ev", by=[], **f)["count"], 60)
        self.assertEqual([g["total"] for g in ok(self.svc, "compare", source="ev", groups=both, **f)["groups"]], [30, 30])
        self.assertEqual(ok(self.svc, "outliers", source="ev", rows="kind", cols="time:hour", **f)["total"], 60)
        self.assertEqual(ok(self.svc, "tracks", source="ev", op="summary", id="kind", **f)["time_range"],
                         ["2026-03-01T01:00:00", "2026-03-01T01:59:00"])
        self.assertEqual(ok(self.svc, "export", source="ev", path="hour.csv", **f)["rows"], 60)
        v = self.show(targets="ev", **f)
        self.assertEqual((v["n"], v["time"]), (60, {"column": "t", "tz": "America/New_York", "from": BASE + H, "to": BASE + 2 * H}))
        self.assertEqual([type(v["time"][k]) for k in ("from", "to")], [int, int])
        # tracks читає межі без зсуву в поясі tz, як решта інструментів: 03:00–03:59 за Києвом — та сама година
        kyiv = ok(self.svc, "tracks", source="ev", op="summary", id="kind", time_from="2026-03-01T03:00:00",
                  time_to="2026-03-01T03:59:59", tz="Europe/Kyiv")
        self.assertEqual((kyiv["rows"], kyiv["time_range"][0]), (60, "2026-03-01T01:00:00"))
        self.assertEqual(ok(self.svc, "find", source="ev", time_from="2026-03-01T03:00:00", time_to="2026-03-01T03:59:59",
                            tz="Europe/Kyiv")["count"], 60)

    def test_column_named_t_is_refused_when_it_is_not_the_time(self):
        # у наборі temp час — ts, а t — число: у властивостях точки назву t займає час рядка, і колонка мовчки загубилась би
        out = self.svc.call("show", {"targets": "temp", "columns": ["t"]})
        self.assertEqual(out.get("code"), "bad_params")
        self.assertIn("«t»", out["error"])
        self.assertEqual(self.body(self.show(targets="temp"))["features"][0]["properties"], {"t": BASE})
        self.assertEqual(self.body(self.show(targets="ev", columns=["t"]))["features"][0]["properties"], {"t": BASE})   # тут t і є час

    def test_points_carry_epoch_seconds(self):
        feats = self.body(self.show(targets="ev", columns=["kind"]))["features"]
        self.assertEqual([f["properties"] for f in feats[:2]], [{"kind": "a", "t": BASE}, {"kind": "b", "t": BASE + 60}])
        self.assertTrue(all(isinstance(f["properties"]["t"], int) for f in feats))
        self.assertEqual(self.body(self.show(targets="plain"))["features"][0]["properties"], {})

    def test_window_points(self):
        v = self.show(targets="ev")
        state = lambda: (len(self.svc.views), self.svc.version, len(self.svc.steps), self.svc.views[v["id"]]["body"])   # noqa: E731
        before = state()
        fc = self.frame(v, BASE + H, BASE + 2 * H)
        ts = [f["properties"]["t"] for f in fc["features"]]
        # піввідкрите вікно: рядок рівно на t0 є, рівно на t1 — немає
        self.assertEqual((fc["n"], len(ts), min(ts), max(ts)), (60, 60, BASE + H, BASE + 2 * H - 60))
        self.assertEqual(fc["n"], self.svc.tables.count("ev", time_from="2026-03-01T01:00:00", time_to="2026-03-01T01:59:59"))
        self.assertEqual(self.frame(v, BASE + H)["n"], N - 60)
        self.assertEqual(self.frame(v, None, BASE + H)["n"], 60)
        self.assertEqual(self.frame(v, BASE + H + 0.5, BASE + H + 60.5)["n"], 1)   # дробові межі: лише рядок 01:01
        empty = self.frame(v, BASE - H, BASE)
        self.assertEqual((empty["features"], empty["n"]), ([], 0))
        self.assertEqual(self.svc.render_view(v["id"]), (before[3], "application/geo+json", {}))
        self.assertEqual(state(), before)   # ні нового відображення, ні кроку, ні зміни сцени
        fc = self.frame(self.show(targets="big", mode="points"), BASE, BASE + 90 * H)   # 5400 рядків вікна — уже вибірка
        self.assertEqual(fc["n"], 5400)
        self.assertTrue(0 < len(fc["features"]) <= AUTO_POINTS_MAX)

    def test_window_replaces_the_views_own_window(self):
        v = self.show(targets="ev", where=KIND_A, time_to="2026-03-01T00:59:59")
        self.assertEqual(v["n"], 30)
        fc = self.frame(v, BASE + 5 * H, BASE + 6 * H)
        ts = [f["properties"]["t"] for f in fc["features"]]
        self.assertEqual((fc["n"], min(ts), max(ts)), (30, BASE + 5 * H, BASE + 6 * H - 120))   # where лишився, вікно — нове

    def test_window_grid_keeps_cells(self):
        v = self.show(targets="ev", mode="grid", cell_m=200)
        cell = lambda f: tuple(f["geometry"]["coordinates"][0][0] + f["geometry"]["coordinates"][0][2])   # noqa: E731
        whole = {cell(f) for f in self.body(v)["features"]}
        # перша година — два південні ряди: середня широта вибірки інша, а клітинки мають лишитися тими самими
        fc = self.frame(v, BASE, BASE + H)
        self.assertEqual((fc["n"], sum(f["properties"]["count"] for f in fc["features"])), (60, 60))
        self.assertEqual((fc["cell_m"], self.body(v)["cell_m"]), (v["cell_m"], v["cell_m"]))
        self.assertEqual(fc["max"], max(f["properties"]["value"] for f in fc["features"]))
        self.assertLess(len(fc["features"]), len(whole))
        self.assertLessEqual({cell(f) for f in fc["features"]}, whole)
        empty = self.frame(v, BASE - H, BASE)
        self.assertEqual((empty["features"], empty["n"], empty["max"]), ([], 0, 0))

    def test_window_along(self):
        ln = ok(self.svc, "shape", kind="line", points=[[37.0, 48.005], [37.029, 48.005]])["id"]
        along = {"key": "along", "of": ln, "step_m": 500, "max_offset_m": 300}
        v = self.show(targets="ev", along=along)
        bins = len(self.body(v)["features"])
        fc = self.frame(v, BASE + 2 * H, BASE + 4 * H)
        direct = ok(self.svc, "aggregate", source="ev", by=[along], time_from="2026-03-01T02:00:00", time_to="2026-03-01T03:59:59")["count"]
        self.assertGreater(direct, 0)
        self.assertEqual((len(fc["features"]), fc["n"], sum(f["properties"]["count"] for f in fc["features"])), (bins, direct, direct))
        self.assertLess(fc["n"], sum(f["properties"]["count"] for f in self.body(v)["features"]))
        self.assertEqual(fc["cell_m"], 500)
        # порожнє вікно: ділянки траси на місці, усі з нулем
        empty = self.frame(v, BASE - H, BASE)
        self.assertEqual((empty["n"], len(empty["features"]), {f["properties"]["count"] for f in empty["features"]}), (0, bins, {0}))
        # лінію прибрали зі сцени — відображення тримає її геометрію в рецепті й далі віддає ті самі кадри
        ok(self.svc, "remove", targets=[ln])
        self.assertFalse(self.svc.store.has(ln))
        self.assertEqual(self.frame(v, BASE + 2 * H, BASE + 4 * H), fc)
        self.assertEqual(self.c.get(v["url"], params={"t0": BASE + 2 * H, "t1": BASE + 4 * H}).json(), fc)
        # рецепт лишається в сервісі: ні в описі відображення, ні на сцені його полів немає
        on_scene = next(x for x in self.svc.scene()["views"] if x["id"] == v["id"])
        self.assertEqual(set(on_scene), set(v))
        self.assertFalse({"plan", "gen", "recipe", "zone", "along"} & set(v))

    def test_window_density_keeps_frame(self):
        v = self.show(targets="big")
        self.assertEqual((v["mode"], "complete" in v), ("density", False))
        win = (BASE, BASE + 10 * H)
        png, media, head = self.svc.render_view(v["id"], *win)
        img = Image.open(io.BytesIO(png))
        a = np.asarray(img)
        self.assertEqual((media, img.mode, img.size), ("image/png", "RGBA", Image.open(io.BytesIO(self.svc.views[v["id"]]["body"])).size))
        # рамка — та, що у відображення: точки вікна стоять у своїх пікселях
        w, s, e, n = self.svc.views[v["id"]]["meta"]["bounds"]
        p = self.svc.tables.values("big", ["t"], time_to="2026-03-01T09:59:59")
        h = np.histogram2d(p["lat"], p["lon"], bins=[img.height, img.width], range=[[s, n], [w, e]])[0][::-1]
        np.testing.assert_array_equal(a[..., 3] > 0, h > 0)
        self.assertEqual(head, {"X-Geo-N": "600", "X-Geo-Max": str(int(h.max()))})
        # закріплена шкала: той самий кадр під більший vmax блідіший, а max лишається його власним
        pale, _, head2 = self.svc.render_view(v["id"], *win, vmax=1000)
        self.assertLess(int(np.asarray(Image.open(io.BytesIO(pale)))[..., 3].max()), int(a[..., 3].max()))
        self.assertEqual(head2, head)
        empty, _, head = self.svc.render_view(v["id"], BASE - H, BASE)
        z = np.asarray(Image.open(io.BytesIO(empty)))
        self.assertEqual((z.shape, int(z[..., 3].max()), head), (a.shape, 0, {"X-Geo-N": "0", "X-Geo-Max": "0"}))

    def test_density_with_its_own_window_frames_all_rows(self):
        # власне вікно відображення — перша година (точки біля 37.0°); кадр другої години лежить біля 37.5° і має вміститись
        v = self.show(targets="mv", mode="density", time_to="2026-03-01T00:59:59")
        self.assertEqual(v["n"], 100)
        self.assertTrue(v["bounds"][0] < 37.0 and v["bounds"][2] > 37.5, v["bounds"])
        stored = np.asarray(Image.open(io.BytesIO(self.svc.views[v["id"]]["body"])))
        png, _, head = self.svc.render_view(v["id"], BASE + H, BASE + 2 * H)
        a = np.asarray(Image.open(io.BytesIO(png)))
        half = a.shape[1] // 2
        self.assertEqual((a.shape, head["X-Geo-N"]), (stored.shape, "100"))
        self.assertEqual([bool((x[:, :half, 3] > 0).any()) for x in (stored, a)], [True, False])   # захід: лише власне вікно
        self.assertEqual([bool((x[:, half:, 3] > 0).any()) for x in (stored, a)], [False, True])   # схід: лише кадр другої години
        # без власного вікна рамка — як була: за рядками самого відображення
        self.assertEqual(self.show(targets="mv", mode="density")["bounds"], v["bounds"])

    def test_grid_frame_tells_its_cell_size(self):
        v = self.show(targets="wide", mode="grid", cell_m=100, time_to="2026-03-01T00:59:59")   # одна година — 60 клітинок по 100 м
        self.assertEqual((v["cell_m"], self.body(v)["cell_m"], len(self.body(v)["features"])), (100, 100, 60))
        # увесь набір — 4900 клітинок по 100 м, понад межу: клітинки кадру більші, і кадр сам каже їхній розмір
        fc = self.frame(v, BASE, BASE + 100 * H)
        ring = fc["features"][0]["geometry"]["coordinates"][0]
        self.assertEqual((fc["n"], fc["cell_m"]), (4900, 250))
        self.assertAlmostEqual((ring[2][1] - ring[0][1]) * 111_320, fc["cell_m"], delta=0.5)   # координати округлено
        self.assertEqual(self.c.get(v["url"], params={"t0": BASE, "t1": BASE + 100 * H}).json()["cell_m"], 250)

    def test_other_modes_and_sets_without_time_keep_the_stored_body(self):
        recipe = {"name": "ev", "where": KIND_A, "zone": None, "time_from": "2026-03-01T01:00:00", "time_to": None, "tz": None}
        m = self.svc._add_view({"dataset": "ev", "mode": "tracks", "n": 1}, b'{"stored": true}', "application/geo+json", recipe)
        self.assertEqual((m["time"], m["where"]), ({"column": "t", "tz": "UTC", "from": BASE + H, "to": None}, KIND_A))
        self.assertEqual(self.svc.render_view(m["id"], BASE, BASE + H), (b'{"stored": true}', "application/geo+json", {}))
        plain = self.show(targets="plain")
        self.assertEqual(self.svc.render_view(plain["id"], BASE, BASE + H)[0], self.svc.views[plain["id"]]["body"])
        self.assertNotIn("time", self.svc._add_view({"mode": "x"}, b"", "image/png"))   # без рецепта meta не чіпається
        for bad in ((float("nan"), None, None), (BASE, BASE - 1, None), (BASE, None, 0), ("1", None, None)):
            with self.assertRaises(ValueError, msg=bad):
                self.svc.render_view(plain["id"], *bad)
        with self.assertRaises(KeyError):
            self.svc.render_view("v999", BASE, BASE + H)

    def test_http_route(self):
        v = self.show(targets="ev")
        stored = self.svc.views[v["id"]]["body"]
        steps = len(self.c.get("/api/geo/steps").json()["steps"])
        r = self.c.get(v["url"], params={"t0": BASE + H, "t1": BASE + 2 * H})
        self.assertEqual((r.status_code, r.json()["n"], len(r.json()["features"]), r.headers["cache-control"]), (200, 60, 60, "no-store"))
        self.assertEqual(self.c.get(v["url"], params={"t1": BASE + H / 2}).json()["n"], 30)
        self.assertEqual(self.c.get(v["url"], params={"t0": BASE - H, "t1": BASE}).json(),
                         {"type": "FeatureCollection", "features": [], "n": 0, "max": None})
        self.assertEqual(self.c.get(v["url"]).content, stored)
        self.assertEqual(self.c.get(v["url"] + "?t0=&t1=").content, stored)
        d = self.show(targets="big")
        r = self.c.get(d["url"], params={"t0": BASE, "t1": BASE + 10 * H, "vmax": 50})
        self.assertEqual((r.status_code, r.headers["content-type"], r.headers["x-geo-n"], r.content[:8]),
                         (200, "image/png", "600", b"\x89PNG\r\n\x1a\n"))
        self.assertGreater(int(r.headers["x-geo-max"]), 0)
        self.assertNotIn("x-geo-n", self.c.get(d["url"]).headers)
        for q in ("t0=abc", "t1=nan", "t0=inf", f"t0={BASE + H}&t1={BASE}", "t0=0&vmax=0", "vmax=-1", "vmax=x"):
            self.assertEqual(self.c.get(f"{v['url']}?{q}").status_code, 400, q)
        self.assertEqual(self.c.get("/api/geo/view/v999.geojson?t0=0").status_code, 404)
        self.assertEqual(self.c.get(v["url"].replace(".geojson", ".png") + "?t0=0").status_code, 404)
        # сеанс: своє відображення за своїм id; у журнал і на сцену кадри не потрапляють
        sv = self.c.post("/api/geo/call/show?session=a", json={"targets": "ev", "where": KIND_A}).json()["views"][0]
        self.assertEqual(self.c.get(sv["url"], params={"session": "a", "t0": BASE, "t1": BASE + H}).json()["n"], 30)
        self.assertEqual(len(self.c.get("/api/geo/steps").json()["steps"]), steps + 1)   # лише show великого набору
        self.assertEqual(len(self.c.get("/api/geo/steps?session=a").json()["steps"]), 1)
        self.assertEqual(len(self.c.get("/api/geo/scene?session=a").json()["views"]), 1)


class Span(unittest.TestCase):
    def test_half_open_window_is_exact_for_any_time_type(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "days.parquet")
            duckdb.connect().execute(f"""copy (select 37.0 lon, 48.0 lat, date '2026-03-01' + cast(i as integer) d,
                cast(timestamp '2026-03-01' + to_milliseconds(i * 400) as timestamp_ns) ns from range(5) r(i)) to '{path}' (format parquet)""")
            t = Tables()
            t.load(path, name="days", time="d")
            t.load(path, name="fine", time="ns")
            t.add_points("bare", [37.0], [48.0])
            day = lambda d, h=0: BASE + (d - 1) * 86400 + h * H               # noqa: E731
            n = lambda name, a, b: t.count(name, where=t.span(name, a, b))   # noqa: E731
            # дата — це її північ UTC: у вікні від 22:00 першого до 22:00 третього лежать 2 і 3 березня
            self.assertEqual((n("days", day(1, 22), day(3, 22)), n("days", day(2), day(4)), n("days", day(2) + 1, day(4) + 1)), (2, 2, 2))
            self.assertEqual((n("days", None, day(1)), n("days", day(5), None), n("days", None, None)), (0, 1, 5))
            self.assertEqual(n("fine", BASE + 0.4, BASE + 1.2), 2)   # 0,4 і 0,8 с; рядок рівно на 1,2 с — уже ні
            self.assertEqual(t.points("days")["t"][:2], [BASE, BASE + 86400])
            self.assertIsNone(t.points("bare")["t"])
            with self.assertRaisesRegex(ValueError, "часового стовпця"):
                t.span("bare", 0, 1)
            with self.assertRaisesRegex(ValueError, "секунд епохи"):
                t.span("days", float("nan"))


if __name__ == "__main__":
    unittest.main()
