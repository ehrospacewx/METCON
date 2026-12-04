#!/usr/bin/env python3
"""Build the model grids behind Metcon's Prog Charts > Forecast Layers map.

GFS 0.25 deg comes from NOAA's open-data copy on AWS (only the needed fields, via .idx byte ranges) and ECMWF
IFS 0.25 deg from ECMWF's open data. Each model run is sampled onto one 0.5 deg grid (15-50N, 125-62W), every 3 h from F000 to
F120, and written as one small JSON file per forecast hour plus an index.json:

    <out>/<model>/index.json      run time, grid, list of steps
    <out>/<model>/f012.json       {"v": {"temperature_850hPa": [10, [ints or null, ...]], ...}}

Values are stored as integers (value * scale), delta-coded along each row of the grid so files stay small;
the page undoes the deltas and divides by the scale.
Variable names match what the page asks for. A model is only rebuilt when a newer complete run exists,
so the hourly workflow is cheap when nothing changed. Writes <out>/.changed when anything was rebuilt.

Usage: python scripts/build_grids.py --out out [--model gfs|ecmwf|all] [--force]
"""
import argparse, datetime as dt, json, math, os, shutil, sys, tempfile, time, urllib.error, urllib.request

import numpy as np

LAT0, LAT1, LON0, LON1, D = 15.0, 50.0, -125.0, -62.0, 0.5
LATS = np.round(np.arange(LAT0, LAT1 + 1e-9, D), 3)
LONS = np.round(np.arange(LON0, LON1 + 1e-9, D), 3)
STEPS = list(range(0, 121, 3))
HGT_PL = [1000, 850, 700, 500, 300, 250]
TMP_PL = [850, 700, 500]
RH_PL = [700]
WIND_PL = [850, 700, 500, 300, 250]
UA = {"User-Agent": "Metcon forecast-layers grid builder (45 WS; github.com/ehrospacewx/METCON)"}

# output variable -> scale (stored integer = round(value * scale))
SCALE = {**{f"geopotential_height_{p}hPa": 1 for p in HGT_PL}, **{f"temperature_{p}hPa": 10 for p in TMP_PL},
         **{f"relative_humidity_{p}hPa": 1 for p in RH_PL}, **{f"wind_speed_{p}hPa": 1 for p in WIND_PL},
         **{f"wind_direction_{p}hPa": 1 for p in WIND_PL}, "pressure_msl": 10, "temperature_2m": 10, "dew_point_2m": 10,
         "precip_3h": 100, "cape": 1, "wind_speed_10m": 1, "wind_direction_10m": 1}


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- grid sampling (pure numpy; tested without GRIB)
_ix_cache = {}


def sample(values, lat1d, lon1d):
    """Pick our 0.5 deg points out of a regular lat/lon field (any orientation, 0..360 or -180..180 longitudes)."""
    lat1d = np.asarray(lat1d, float)
    lon1d = ((np.asarray(lon1d, float) + 180.0) % 360.0) - 180.0
    key = (lat1d.size, round(float(lat1d[0]), 4), round(float(lat1d[-1]), 4), lon1d.size, round(float(lon1d[0]), 4), round(float(lon1d[-1]), 4))
    if key not in _ix_cache:
        ii = np.array([int(np.argmin(np.abs(lat1d - la))) for la in LATS])
        jj = np.array([int(np.argmin(np.abs(lon1d - lo))) for lo in LONS])
        if np.max(np.abs(lat1d[ii] - LATS)) > 0.13 or np.max(np.abs(lon1d[jj] - LONS)) > 0.13:
            raise ValueError("source grid does not cover the Metcon region")
        _ix_cache[key] = (ii, jj)
    ii, jj = _ix_cache[key]
    v = np.ma.filled(np.ma.asarray(values, dtype=float), np.nan)
    return v[np.ix_(ii, jj)]


def wind(u, v):
    """u, v in m/s -> (speed kt, meteorological direction deg)."""
    spd = np.hypot(u, v) * 1.943844
    drc = (np.degrees(np.arctan2(-u, -v)) + 360.0) % 360.0
    return spd, drc


def three_hour_precip(acc, f):
    """acc: {(start_h, end_h): field mm}. Return the precipitation that fell from f-3 to f, from whatever
    accumulation buckets the model provides (direct 3 h bucket, 6 h bucket minus first half, or running totals)."""
    if f == 0:
        return None
    if (f - 3, f) in acc:
        return acc[(f - 3, f)]
    for s in range(f - 3, -1, -1):  # any bucket ending at f, minus the same bucket ending at f-3
        if (s, f) in acc and (s, f - 3) in acc:
            return np.maximum(acc[(s, f)] - acc[(s, f - 3)], 0)
    return None


def encode(arr, scale):
    """Integers (value * scale), delta-coded along each row so neighbouring points cost a digit or two:
    the first value of a row, and the first value after a gap (null), is absolute; the rest are differences."""
    a = np.round(np.asarray(arr, float) * scale)
    a = a.reshape(-1, a.shape[-1]) if a.ndim > 1 else a.reshape(1, -1)
    out = []
    for row in a.tolist():
        prev = None
        for x in row:
            if not math.isfinite(x):
                out.append(None)
                prev = None
            else:
                xi = int(x)
                out.append(xi if prev is None else xi - prev)
                prev = xi
    return out


def decode(vals, nx, scale):
    """Inverse of encode (used by the tests; the page does the same in JavaScript)."""
    out, prev = [], None
    for k, x in enumerate(vals):
        if k % nx == 0:
            prev = None
        if x is None:
            out.append(float("nan"))
            prev = None
        else:
            prev = x if prev is None else prev + x
            out.append(prev / scale)
    return out


def write_run(out_dir, model, label, run, fields_by_step, source):
    """fields_by_step: {f: {var: 2-D array}}. Writes step files + index.json into out_dir/model (replaced)."""
    os.makedirs(out_dir, exist_ok=True)
    tmp = os.path.join(out_dir, f".{model}.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    steps, allvars = [], set()
    for f in sorted(fields_by_step):
        flds = fields_by_step[f]
        if not flds:
            continue
        body = {"f": f, "v": {k: [SCALE[k], encode(a, SCALE[k])] for k, a in sorted(flds.items()) if k in SCALE}}
        allvars.update(body["v"])
        name = f"f{f:03d}.json"
        with open(os.path.join(tmp, name), "w") as fh:
            json.dump(body, fh, separators=(",", ":"))
        steps.append({"f": f, "t": (run + dt.timedelta(hours=f)).strftime("%Y-%m-%dT%H:%MZ"), "file": name})
    if not steps:
        raise RuntimeError(f"{model}: nothing decoded")
    idx = {"model": model, "label": label, "source": source, "run": run.strftime("%Y-%m-%dT%H:%MZ"),
           "made": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), "lat0": LAT0, "lon0": LON0, "d": D,
           "ny": int(LATS.size), "nx": int(LONS.size), "vars": sorted(allvars), "steps": steps}
    with open(os.path.join(tmp, "index.json"), "w") as fh:
        json.dump(idx, fh, separators=(",", ":"))
    dest = os.path.join(out_dir, model)
    shutil.rmtree(dest, ignore_errors=True)
    os.replace(tmp, dest)
    log(f"{model}: wrote {len(steps)} steps for run {idx['run']}")


def current_run(out_dir, model):
    try:
        with open(os.path.join(out_dir, model, "index.json")) as fh:
            return dt.datetime.strptime(json.load(fh)["run"], "%Y-%m-%dT%H:%MZ").replace(tzinfo=dt.timezone.utc)
    except Exception:
        return None


# ---------------------------------------------------------------- GRIB decoding (pygrib)
def read_grib(path, f_hint=None):
    """Return {key: (field, grb)} for every message, key = (shortName, typeOfLevel, level, startStep, endStep)."""
    import pygrib
    out = {}
    with pygrib.open(path) as g:
        for m in g:
            try:
                lats, lons = m.latlons()
                field = sample(m.values, lats[:, 0], lons[0, :])
            except Exception as e:  # unexpected grid: skip the message, keep going
                log("  skip", m.shortName, m.typeOfLevel, getattr(m, "level", ""), e)
                continue
            s0 = int(getattr(m, "startStep", 0) or 0)
            s1 = int(getattr(m, "endStep", 0) or 0)
            out[(m.shortName, m.typeOfLevel, int(m.level), s0, s1)] = field
    return out


def pick(msgs, short, tol=None, level=None):
    for (sn, tl, lv, s0, s1), a in msgs.items():
        if sn == short and (tol is None or tl == tol) and (level is None or lv == level):
            return a
    return None


def derive(msgs, f, acc, kelvin=True):
    """Turn decoded messages for one step into Metcon output variables."""
    o, K = {}, (273.15 if kelvin else 0.0)
    for p in HGT_PL:
        a = pick(msgs, "gh", "isobaricInhPa", p)
        if a is not None:
            o[f"geopotential_height_{p}hPa"] = a
    for p in TMP_PL:
        a = pick(msgs, "t", "isobaricInhPa", p)
        if a is not None:
            o[f"temperature_{p}hPa"] = a - K
    for p in RH_PL:
        a = pick(msgs, "r", "isobaricInhPa", p)
        if a is not None:
            o[f"relative_humidity_{p}hPa"] = a
    for p in WIND_PL:
        u, v = pick(msgs, "u", "isobaricInhPa", p), pick(msgs, "v", "isobaricInhPa", p)
        if u is not None and v is not None:
            o[f"wind_speed_{p}hPa"], o[f"wind_direction_{p}hPa"] = wind(u, v)
    a = pick(msgs, "prmsl") if pick(msgs, "prmsl") is not None else pick(msgs, "msl")
    if a is not None:
        o["pressure_msl"] = a / 100.0
    a = pick(msgs, "2t")
    if a is not None:
        o["temperature_2m"] = a - K
    a = pick(msgs, "2d")
    if a is not None:
        o["dew_point_2m"] = a - K
    u, v = pick(msgs, "10u"), pick(msgs, "10v")
    if u is not None and v is not None:
        o["wind_speed_10m"], o["wind_direction_10m"] = wind(u, v)
    a = pick(msgs, "cape", "surface")
    if a is None:
        a = pick(msgs, "mucape")
    if a is not None:
        o["cape"] = a
    pr = three_hour_precip(acc, f)
    if pr is not None:
        o["precip_3h"] = pr
    return o


# ---------------------------------------------------------------- GFS (NOAA Open Data on AWS)
# NOAA's own copy of the GFS on AWS: same pgrb2 0.25 deg files as NOMADS, built for automated downloads, no rate limit.
# Each file has a small .idx listing where every field starts, so only the fields we need are downloaded (HTTP ranges).
GFS_AWS = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
GFS_WANT = ({("HGT", f"{p} mb") for p in HGT_PL} | {("TMP", f"{p} mb") for p in TMP_PL} | {("RH", f"{p} mb") for p in RH_PL}
            | {(v, f"{p} mb") for p in WIND_PL for v in ("UGRD", "VGRD")}
            | {("PRMSL", "mean sea level"), ("TMP", "2 m above ground"), ("DPT", "2 m above ground"),
               ("UGRD", "10 m above ground"), ("VGRD", "10 m above ground"), ("APCP", "surface"), ("CAPE", "surface")})


def http(url, tries=4, headers=None):
    """GET with retries; returns bytes, or None on 404."""
    err = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={**UA, **(headers or {})})
            with urllib.request.urlopen(req, timeout=180) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            err = e
        except Exception as e:  # network hiccup: back off and retry
            err = e
        time.sleep(5 * (k + 1))
    raise RuntimeError(f"{url}: {err}")


def idx_ranges(idx_text, want=GFS_WANT):
    """Byte ranges (start, end-or-None) of the wanted fields in a GRIB2 file, from its .idx, adjacent ones merged."""
    rows = []
    for line in idx_text.splitlines():
        parts = line.split(":")
        if len(parts) >= 6 and parts[1].isdigit():
            rows.append((int(parts[1]), parts[3], parts[4]))
    picks = []
    for k, (off, var, lev) in enumerate(rows):
        if (var, lev) in want:
            picks.append([off, rows[k + 1][0] - 1 if k + 1 < len(rows) else None])
    merged = []
    for r in picks:
        if merged and merged[-1][1] is not None and r[0] == merged[-1][1] + 1:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [tuple(r) for r in merged]


def gfs_url(run, f):
    d, h = run.strftime("%Y%m%d"), run.strftime("%H")
    return f"{GFS_AWS}/gfs.{d}/{h}/atmos/gfs.t{h}z.pgrb2.0p25.f{f:03d}"


def gfs_latest():
    now = dt.datetime.now(dt.timezone.utc)
    t = now.replace(minute=0, second=0, microsecond=0, hour=now.hour // 6 * 6)
    for _ in range(6):
        if http(gfs_url(t, STEPS[-1]) + ".idx"):  # run is complete through our last step
            return t
        t -= dt.timedelta(hours=6)
    return None


def gfs_build(out_dir, force):
    run = gfs_latest()
    if not run:
        log("gfs: no complete run found on NOAA's AWS bucket")
        return False
    if not force and current_run(out_dir, "gfs") == run:
        log(f"gfs: {run:%Y-%m-%d %HZ} already published")
        return False
    log(f"gfs: building {run:%Y-%m-%d %HZ}")
    acc, steps = {}, {}
    with tempfile.TemporaryDirectory() as td:
        for f in STEPS:
            url = gfs_url(run, f)
            idx = http(url + ".idx")
            if not idx:
                log(f"gfs: F{f:03d} missing, skipped")
                continue
            ranges = idx_ranges(idx.decode("utf-8", "replace"))
            path = os.path.join(td, f"f{f:03d}.grb2")
            with open(path, "wb") as fh:
                for a, b in ranges:
                    fh.write(http(url, headers={"Range": f"bytes={a}-{'' if b is None else b}"}) or b"")
            msgs = read_grib(path)
            for (sn, tl, lv, s0, s1), arr in msgs.items():
                if sn == "tp":
                    acc[(s0, s1)] = arr
            steps[f] = derive(msgs, f, acc)
            if f % 24 == 0:
                log(f"gfs: F{f:03d} done ({len(ranges)} ranges, {len(steps[f])} fields)")
    write_run(out_dir, "gfs", "GFS", run, steps, "NOAA NCEP GFS 0.25° (NOAA Open Data on AWS)")
    return True


# ---------------------------------------------------------------- ECMWF IFS open data
def ecmwf_build(out_dir, force):
    from ecmwf.opendata import Client
    c = Client(source="ecmwf", model="ifs", resol="0p25")
    run = c.latest(type="fc", step=STEPS[-1], param="msl")
    run = run.replace(tzinfo=dt.timezone.utc) if run.tzinfo is None else run
    if not force and current_run(out_dir, "ecmwf") == run:
        log(f"ecmwf: {run:%Y-%m-%d %HZ} already published")
        return False
    base = dict(date=run.strftime("%Y%m%d"), time=run.hour, type="fc", step=STEPS)
    pl_params = ["gh", "t", "r", "u", "v"]
    with tempfile.TemporaryDirectory() as td:
        files = []
        p_pl = os.path.join(td, "pl.grib2")
        c.retrieve(**base, param=pl_params, levelist=sorted(set(HGT_PL + TMP_PL + RH_PL + WIND_PL)), target=p_pl)
        files.append(p_pl)
        for params in (["msl", "2t", "2d", "10u", "10v", "tp"], ["msl", "2t", "10u", "10v", "tp"]):  # 2d is optional
            p = os.path.join(td, "sfc.grib2")
            try:
                c.retrieve(**base, param=params, target=p)
                files.append(p)
                break
            except Exception as e:
                log("ecmwf: surface request failed, retrying with fewer params:", e)
        try:
            p = os.path.join(td, "cape.grib2")
            c.retrieve(**base, param=["mucape"], target=p)
            files.append(p)
        except Exception as e:
            log("ecmwf: no CAPE in open data this run:", e)
        by_step = {f: {} for f in STEPS}
        for path in files:
            for key, a in read_grib(path).items():
                f = key[4]
                if f in by_step:
                    by_step[f][key] = a
        acc, steps = {}, {}
        for f in STEPS:
            tp = pick(by_step[f], "tp")
            if tp is not None:
                acc[(0, f)] = tp * 1000.0  # m since run start -> mm
            steps[f] = derive(by_step[f], f, acc)
    write_run(out_dir, "ecmwf", "ECMWF", run, steps, "ECMWF IFS 0.25° open data")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    ap.add_argument("--model", default="all", choices=["all", "gfs", "ecmwf"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    changed, failed = False, []
    for name, fn in (("gfs", gfs_build), ("ecmwf", ecmwf_build)):
        if a.model not in ("all", name):
            continue
        try:
            changed |= fn(a.out, a.force)
        except Exception as e:  # one model failing must not block the other
            log(f"{name}: FAILED: {e}")
            failed.append(name)
    if changed:
        open(os.path.join(a.out, ".changed"), "w").close()
    if failed and not changed:
        sys.exit(1)


if __name__ == "__main__":
    main()
