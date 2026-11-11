"""
calib_abc.py — этап 3 ТЗ: три градуировки на одном тест-сете + половина этапа 4 (чувствительность синтеза).

Запуск после synth_co_library.py (из той же папки, среда hapi):
    python calib_abc.py

Деление по уровням (крайние — в градуировку), одинаковое для всех вариантов:
    градуировка/привязка: 10, 24, 64, 160, 320, 640, 1600, 3200, 5600, 9600, 11200   (11 уровней)
    тест-сет:             16, 40, 100, 240, 480, 1000, 2000, 4000, 6400, 8000       (10 уровней)

Варианты:
    A — «живая» градуировка: CLS-отклик по опорному живому спектру (CO_640) + градуировочная кривая
        отклик→концентрация по 11 живым уровням (монотонная интерполяция в лог-координатах).
        Приближение практики Заказчика; его точный алгоритм (поддиапазоны, окна) может отличаться.
    B — синтетическая библиотека + привязка по ОДНОМУ живому спектру (CO_640): масштаб f_B.
    C — библиотека + привязка по ТРЁМ (CO_24, CO_640, CO_5600): масштаб f_C(C) = a + b·lg C.

Критерий K1 (ТЗ): δ = (найдено − введено)/введено при C ≥ C0, ниже — (найдено − введено)/C0; C0 = 100 мг/м³; |δ| ≤ 3 %.

Чувствительность (этап 4, часть): библиотека пересчитывается при вариациях — γ×1,03 (азот вместо «air»),
T ± 5 K, ILS из CO_24 вместо CO_16, базовая 3-й степени, окно 2060–2235 — и смотрим сдвиг найдено/введено
на уровнях 10, 480, 11200. Результат: _analysis/calib_abc.csv, calib_abc.png, sensitivity.csv
"""
import os, sys, glob, json
import numpy as np
from scipy.optimize import least_squares
from scipy.interpolate import PchipInterpolator
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synth_co_library as S

TRAIN = [10, 24, 64, 160, 320, 640, 1600, 3200, 5600, 9600, 11200]
TEST = [16, 40, 100, 240, 480, 1000, 2000, 4000, 6400, 8000]
REF_A = 640; ANCHOR_B = 640; ANCHORS_C = [24, 640, 5600]
C0 = 100.0; LIMIT = 0.03
RUN_SENSITIVITY = True

def k1_error(found, nominal):
    return (found - nominal) / nominal if nominal >= C0 else (found - nominal) / C0

# ---------- данные ----------
def load_live():
    files = sorted(glob.glob(os.path.join(S.DIR_LIVE, "CO_*.spe")), key=S.live_level)
    live = {}
    for f in files:
        x, A, meta = S.read_spe(f); m = (x > S.WIN[0]) & (x < S.WIN[1])
        live[S.live_level(f)] = dict(nu=x[m], A=A[m], noise=S.noise_of(x, A), file=os.path.basename(f))
    return live

def load_library():
    z = np.load(os.path.join(S.DIR_OUT, "library_CO_241013.npz"))
    return z["levels"], z["A"], z["nu"], json.loads(str(z["passport"]))

# ---------- вариант A: CLS по живому опорному спектру + градуировочная кривая ----------
def cls_score(A_meas, nu, K):
    """Линейный CLS: A = s·K + b0 + b1·x + b2·x²  →  s (отклик). K — опорный живой спектр за вычетом его базовой."""
    xw = (nu - nu.mean()) / (nu.max() - nu.min())
    X = np.column_stack([K, np.ones_like(nu), xw, xw ** 2])
    coef, *_ = np.linalg.lstsq(X, A_meas, rcond=None)
    return coef[0]

def variant_A(live):
    nu = live[REF_A]["nu"]; xw = (nu - nu.mean()) / (nu.max() - nu.min())
    # опорный спектр без базовой
    Kraw = live[REF_A]["A"]
    low = Kraw < np.percentile(Kraw, 20); cb = np.polyfit(xw[low], Kraw[low], 2)   # базовая по точкам между линиями (нижняя огибающая)
    K = Kraw - np.polyval(cb, xw)
    s_train = np.array([cls_score(live[c]["A"], nu, K) for c in TRAIN]); c_train = np.array(TRAIN, float)
    order = np.argsort(s_train)
    curve = PchipInterpolator(np.log(s_train[order]), np.log(c_train[order]), extrapolate=True)   # монотонная кривая lg C(lg s)
    def predict(A_meas): return float(np.exp(curve(np.log(max(cls_score(A_meas, nu, K), 1e-9)))))
    return predict, dict(s_train=s_train)

# ---------- варианты B и C: библиотека + привязка ----------
def lib_fit(A_meas, nu, lib, levels, c0, baseline_order=2):
    xw = (nu - nu.mean()) / (nu.max() - nu.min())
    nb = baseline_order + 1
    def resid(p): return S.lib_interp(lib, levels, p[0]) + sum(p[1 + i] * xw ** i for i in range(nb)) - A_meas
    best = None
    for start in [min(max(s, 1e-3), levels[-1] * 0.99) for s in (c0 * 0.7, c0, c0 * 1.4)]:
        r = least_squares(resid, [start] + [0] * nb, bounds=([0] + [-1] * nb, [levels[-1]] + [1] * nb), x_scale=[c0] + [1e-3] * nb)
        if best is None or r.cost < best.cost: best = r
    return best.x[0], np.sqrt(np.mean(best.fun ** 2))

def variant_B(live, lib, levels):
    c_lib, _ = lib_fit(live[ANCHOR_B]["A"], live[ANCHOR_B]["nu"], lib, levels, ANCHOR_B)
    f = c_lib / ANCHOR_B
    def predict(A_meas, nu): return lib_fit(A_meas, nu, lib, levels, 500)[0] / f
    return predict, dict(f_B=f)

def variant_C(live, lib, levels):
    ratios = []
    for c in ANCHORS_C:
        c_lib, _ = lib_fit(live[c]["A"], live[c]["nu"], lib, levels, c); ratios.append(c_lib / c)
    a, b = np.polyfit(np.log10(ANCHORS_C), ratios, 1)[::-1]            # f(C) = a + b·lg C
    def predict(A_meas, nu):
        c_lib = lib_fit(A_meas, nu, lib, levels, 500)[0]
        for _ in range(3): c_lib_corr = c_lib / (a + b * np.log10(max(c_lib, 1)))   # f зависит от C — пара итераций
        return c_lib_corr
    return predict, dict(f_C=(a, b), ratios=ratios)

# ---------- оценка ----------
def evaluate(live, lib, levels):
    predA, infoA = variant_A(live); predB, infoB = variant_B(live, lib, levels); predC, infoC = variant_C(live, lib, levels)
    print(f"привязка B: f = {infoB['f_B']:.4f} (CO_{ANCHOR_B});  привязка C: f(C) = {infoC['f_C'][0]:.4f} + {infoC['f_C'][1]:+.4f}·lg C, по точкам {np.round(infoC['ratios'], 4)}")
    rows = []
    for c in TEST:
        d = live[c]; fa, fb, fc = predA(d["A"]), predB(d["A"], d["nu"]), predC(d["A"], d["nu"])
        rows.append((c, fa, fb, fc, k1_error(fa, c), k1_error(fb, c), k1_error(fc, c)))
    print(f"\nтест-сет ({len(TEST)} живых спектров, не участвовавших ни в одной градуировке); δ по K1, C0 = {C0:.0f} мг/м³:")
    print(f"  {'введено':>8s} | {'A найдено':>10s} {'δA':>7s} | {'B найдено':>10s} {'δB':>7s} | {'C найдено':>10s} {'δC':>7s}")
    for r in rows:
        print(f"  {r[0]:8.0f} | {r[1]:10.1f} {100*r[4]:+6.2f}% | {r[2]:10.1f} {100*r[5]:+6.2f}% | {r[3]:10.1f} {100*r[6]:+6.2f}%")
    for name, i in (("A", 4), ("B", 5), ("C", 6)):
        e = np.array([r[i] for r in rows]); ok = int((np.abs(e) <= LIMIT).sum())
        print(f"  вариант {name}: в допуске {ok}/{len(rows)}, max|δ| = {100*np.abs(e).max():.2f} %, среднее смещение {100*e.mean():+.2f} %")
    with open(os.path.join(S.DIR_OUT, "calib_abc.csv"), "w", encoding="utf-8") as fh:
        fh.write("nominal;A;B;C;dA;dB;dC\n"); [fh.write(";".join(f"{v}" for v in r) + "\n") for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4.5)); cn = [r[0] for r in rows]
    for name, i, mk in (("A — живая CLS", 4, "s"), ("B — синтез + 1 спектр", 5, "o"), ("C — синтез + 3 спектра", 6, "^")):
        ax.semilogx(cn, [100 * r[i] for r in rows], mk + "-", label=name)
    ax.axhspan(-3, 3, color="g", alpha=0.12, label="±3 % (K1)"); ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("введено, мг/м³"); ax.set_ylabel("δ, %"); ax.set_title("тест-сет: погрешность по K1"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(S.DIR_OUT, "calib_abc.png"), dpi=130); plt.close(fig)
    return rows

# ---------- чувствительность синтеза (этап 4, часть) ----------
def sensitivity(live, levels_ref, lib_ref):
    probe = [10, 480, 11200]
    def ratios_for(lib, levels, nu_inst, baseline_order=2, win=None):
        out = []
        for c in probe:
            d = live[c]; A, nu = d["A"], d["nu"]
            if win is not None:
                m = (nu > win[0]) & (nu < win[1]); A, nu = A[m], nu[m]
                mi = (nu_inst > win[0]) & (nu_inst < win[1]); lib_w = lib[:, mi]
            else: lib_w = lib
            out.append(lib_fit(A, nu, lib_w, levels, c, baseline_order)[0] / c)
        return np.array(out)
    nu_inst = live[probe[0]]["nu"]; xk_ref, k_ref, shift_ref = (lambda z: (z["xk"], z["k"], z["shift"]))(np.load(os.path.join(S.DIR_OUT, "ils_241013.npz")))
    base = ratios_for(lib_ref, levels_ref, nu_inst)
    results = [("базовый (CO_16, T=463.15, air, base 2, окно 1980–2260)", base)]
    import hapi
    def lib_with(T=S.T_CELL, diluent={"air": 1.0}, xk=xk_ref, k=k_ref, shift=shift_ref):
        N = S.P_ATM * 101325 / (S.kB * T) * 1e-6
        nu, sig = hapi.absorptionCoefficient_Voigt(SourceTables="CO_all", Environment={"T": T, "p": S.P_ATM}, Diluent=diluent,
                                                   WavenumberRange=(S.WIN[0] - S.PAD, S.WIN[1] + S.PAD), WavenumberStep=S.HR_STEP,
                                                   WavenumberWing=25.0, IntensityThreshold=1e-28, HITRAN_units=True)
        lib = []
        for c in levels_ref:
            T_ = np.exp(-sig * N * S.mgm3_to_ppm(c) * 1e-6 * S.L_CM)
            from scipy.signal import fftconvolve
            Tc = fftconvolve(T_, k, mode="same"); lib.append(-np.log10(np.clip(np.interp(nu_inst - np.polyval(shift, nu_inst), nu, Tc), 1e-12, None)))
        return np.array(lib)
    hapi.db_begin(S.DIR_HITRAN)
    results.append(("γ × 1,03 (уширение азотом вместо air)", ratios_for(lib_with(diluent={"air": 1.03}), levels_ref, nu_inst)))
    results.append(("T = 458 K", ratios_for(lib_with(T=458.15), levels_ref, nu_inst)))
    results.append(("T = 468 K", ratios_for(lib_with(T=468.15), levels_ref, nu_inst)))
    xk2, k2, sh2 = S.measure_ils(os.path.join(S.DIR_LIVE, "CO_24.spe"), plot=False)
    results.append(("ILS из CO_24", ratios_for(lib_with(xk=xk2, k=k2, shift=sh2), levels_ref, nu_inst)))
    results.append(("базовая 3-й степени", ratios_for(lib_ref, levels_ref, nu_inst, baseline_order=3)))
    results.append(("окно 2060–2235", ratios_for(lib_ref, levels_ref, nu_inst, win=(2060, 2235))))
    print("\nчувствительность найдено/введено (уровни 10 / 480 / 11200 мг/м³), в скобках — сдвиг от базового, %:")
    with open(os.path.join(S.DIR_OUT, "sensitivity.csv"), "w", encoding="utf-8") as fh:
        fh.write("variant;r10;r480;r11200\n")
        for name, r in results:
            dlt = 100 * (r - base)
            print(f"  {name:52s}: {r[0]:.4f} ({dlt[0]:+.2f})  {r[1]:.4f} ({dlt[1]:+.2f})  {r[2]:.4f} ({dlt[2]:+.2f})")
            fh.write(f"{name};{r[0]};{r[1]};{r[2]}\n")
    # ILS из CO_24 возвращает measure_ils, который перезаписал ils_241013.npz — восстановим файл от CO_16
    S.measure_ils(os.path.join(S.DIR_LIVE, S.ILS_FILE), plot=False)

if __name__ == "__main__":
    live = load_live(); levels, lib, nu_lib, passport = load_library()
    print("библиотека:", passport["lines"], "| уровней", len(levels), "| ILS", passport["ils"])
    missing = [c for c in TRAIN + TEST if c not in live]
    if missing: raise SystemExit(f"нет живых спектров для уровней {missing}")
    rows = evaluate(live, lib, levels)
    if RUN_SENSITIVITY and S.USE_HAPI: sensitivity(live, levels, lib)
