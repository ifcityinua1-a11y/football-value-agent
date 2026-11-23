# -*- coding: utf-8 -*-
"""Чесна верифікація ТЗМ v1 vs v2 на завершених матчах.
Дедуплікація за mid. Для кожного завершеного матчу рахуємо ОДНАКОВО:
v1 (незалежні тайми) і v2 (перехідна матриця ліги) — обидва WALK-FORWARD
(rows суворо ДО старту матчу), плюс збережена база ліги (base_*).
"""
import csv, json, glob, os, sys
sys.path.insert(0, os.getcwd())
import scout_fotmob as S
import htft_scen as H

CELLS = H.CELLS
R = "data/fotmob/reports"

def load_csv(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[r["mid"]] = r
    return out

# CSV у пріоритеті (свіжіший прогноз виграє): 2248 > 2134 > 2133 > 2147 > 2145 > 2111
CSV_FILES = ["htft_open_20261121_2248.csv", "htft_open_20261121_2134.csv",
             "htft_open_20261121_2133.csv", "htft_open_20261120_2147.csv",
             "htft_open_20261120_2145.csv", "htft_open_20261121_2111.csv"]
recs_list = [load_csv(os.path.join(R, fn)) for fn in CSV_FILES]

# дедуплікація за mid: свіжіший прогноз виграє; відмову перезаписує чесний прогноз
merged = {}
for recs in recs_list:
    for m, r in recs.items():
        if m not in merged or (merged[m].get("refusal") or "").strip():
            merged[m] = r

_rows_cache, _lid_map = {}, None
def lid_rows_all(lid):
    if lid not in _rows_cache:
        p = f"data/fotmob/tables/{lid}_rows.json"
        _rows_cache[lid] = json.load(open(p)) if os.path.exists(p) else None
    return _rows_cache[lid]

def build_lid_map():
    global _lid_map
    if _lid_map is None:
        _lid_map = {}
        for f in glob.glob("data/fotmob/tables/*_rows.json"):
            lid = f.split("/")[-1].split("_")[0]
            try: rows = json.load(open(f))
            except Exception: continue
            for r in rows:
                _lid_map.setdefault(r["home"], {})[lid] = rows
                _lid_map.setdefault(r["away"], {})[lid] = rows
    return _lid_map

def nrm(s): return "".join(ch for ch in s.lower() if ch.isalnum())

def prep(h, a, ko):
    """Повертає (lid, frows, hs, aw) walk-forward за стартом матчу, або None."""
    lm = build_lid_map()
    mh, ma = lm.get(h, {}), lm.get(a, {})
    both = set(mh.keys()) & set(ma.keys())
    if len(both) != 1: return None
    lid = both.pop()
    rows = mh[lid]
    lim = ko[:19]
    frows = [r for r in rows if r["ts"][:19] < lim and all(r.get(k) is not None for k in ("hg1","ag1","hg2","ag2"))]
    frows.sort(key=lambda r: r["ts"])
    hh, aa = nrm(h), nrm(a)
    hs = [r for r in frows if nrm(r["home"]) == hh]
    aw = [r for r in frows if nrm(r["away"]) == aa]
    return lid, frows, hs, aw

def cp(r, prefix):
    return [(float(r[prefix + c]), c) for c in CELLS if r.get(prefix + c)]

results, pending, nodata = [], [], []
for m in sorted(merged.keys(), key=lambda x: merged[x]["kickoff_kyiv"]):
    r = merged[m]
    if (r.get("refusal") or "").strip(): continue
    try:
        md = S.fetch_md(m)
    except Exception as ex:
        nodata.append((m, r["home"], r["away"], str(ex)[:50])); continue
    if not S._md_finished(md):
        pending.append((m, r["home"], r["away"], r["kickoff_kyiv"])); continue
    e = S.md_extract(md)
    if e is None or e.get("hg") is None or e.get("hg1") is None:
        nodata.append((m, r["home"], r["away"], "немає HT/FT")); continue
    ht = "1" if e["hg1"] > e["ag1"] else ("2" if e["hg1"] < e["ag1"] else "X")
    ft = "1" if e["hg"] > e["ag"] else ("2" if e["hg"] < e["ag"] else "X")
    act = ht + "/" + ft
    bp = sorted(cp(r, "base_"), reverse=True)
    b3s = [c for _, c in bp[:3]]
    pv1 = pv2 = pb3 = None
    prep_r = prep(r["home"], r["away"], r["kickoff_utc"])
    if prep_r:
        lid, frows, hs, aw = prep_r
        # у walk-forward фільтруємо й командні підмножини за тим самим лімітом
        if len(hs) >= 8 and len(aw) >= 8:
            k = len(frows)
            # dummy для "true": прогнозні функції читають rows[k] лише як факт матчу
            dummy = dict(frows[0]) if frows else dict(ts=lim, hg1=0, ag1=0, hg2=0, ag2=0, home="", away="")
            rows_ext = frows + [dummy]
            try:
                P1 = H.predict_match_from_sorted(rows_ext, k, hs, aw)
                P2 = H.predict_v2_from_sorted(rows_ext, k, hs, aw)
                pv1 = [c for _, c in sorted(((P1["P"][c], c) for c in CELLS), reverse=True)[:3]]
                pv2 = [c for _, c in sorted(((P2["P"][c], c) for c in CELLS), reverse=True)[:3]]
                pb3 = [c for _, c in sorted(((P1["base"][c], c) for c in CELLS), reverse=True)[:3]]
            except Exception as ex:
                nodata.append((m, r["home"], r["away"], "model: " + str(ex)[:60]))
    results.append(dict(mid=m, ko=r["kickoff_kyiv"], lg=r["league"], h=r["home"], a=r["away"],
        score=f"{e['hg']}:{e['ag']}", ht=f"{e['hg1']}:{e['ag1']}", act=act,
        v1_1=pv1[0] if pv1 else None, v1_t=pv1[1] if pv1 else None, v1_3=pv1[2] if pv1 else None,
        v2_a=pv2[0] if pv2 else None, v2_b=pv2[1] if pv2 else None, v2_c=pv2[2] if pv2 else None,
        w_top1=pb3[0] if pb3 else None, w_top2=pb3[1] if pb3 else None, w_top3=pb3[2] if pb3 else None,
        s_top1=b3s[0], s_top2=b3s[1], s_top3=b3s[2]))

n = len(results)
has = [x for x in results if x["v1_1"] and x["w_top1"]]
hasb = [x for x in results if x["w_top1"]]
def top1(key, base=None): return sum(1 for x in (base or has) if x[key] == x["act"])
b1 = top1("w_top1", hasb)
b3 = sum(1 for x in hasb if x["act"] in (x["w_top1"], x["w_top2"], x["w_top3"]))
# збережена база (може містити забруднення) — для контролю
sb1 = sum(1 for x in results if x["s_top1"] == x["act"])
sb3 = sum(1 for x in results if x["act"] in (x["s_top1"], x["s_top2"], x["s_top3"]))
v1_1, v2_1 = top1("v1_1"), top1("v2_a")
v1_3 = sum(1 for x in has if x["act"] in (x["v1_1"], x["v1_t"], x["v1_3"]))
v2_3 = sum(1 for x in has if x["act"] in (x["v2_a"], x["v2_b"], x["v2_c"]))
print(f"ЗАВЕРШЕНО: {n} | з walk-forward розрахунком: {len(has)} | база (walk-fwd): {len(hasb)} | pending: {len(pending)} | nodata: {len(nodata)}")
print(f"ТОП-1: v1 {v1_1}/{len(has)} | v2 {v2_1}/{len(has)} | база(body) {b1}/{len(hasb)} | база(body, saved) {sb1}/{n}")
print(f"ТОП-3: v1 {v1_3}/{len(has)} | v2 {v2_3}/{len(has)} | база(body) {b3}/{len(hasb)} | база(body, saved) {sb3}/{n}")
json.dump(dict(results=results, pending=pending, nodata=nodata,
    summary=dict(n=n, nw=len(has), pending=len(pending), nodata=len(nodata),
        v2_1=v2_1, b_1=b1, v1_3=v1_3, v2_3=v2_3, b_3=b3, sb_1=sb1, sb_3=sb3)),
    open("/tmp/htft_verify_v2.json", "w"), ensure_ascii=False, indent=1)
for x in results:
    f1 = ("ВЛУЧАВ" if x["v1_1"] == x["act"] else ("т-3" if x["act"] in (x["v1_1"], x["v1_t"], x["v1_3"]) else "-")) if x["v1_1"] else "—"
    f2 = ("ВЛУЧАВ" if x["v2_a"] == x["act"] else ("т-3" if x["act"] in (x["v2_a"], x["v2_b"], x["v2_c"]) else "-")) if x["v2_a"] else "—"
    print(f'{x["ko"]} | {x["lg"][:12]:12} | {x["h"]} {x["score"]}({x["ht"]}) {x["a"]} | акт {x["act"]} | v1 {str(x["v1_1"]):5} {f1} | v2 {str(x["v2_a"]):5} {f2} | база {x["w_top1"]}')
