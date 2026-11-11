"""
synth_co_library.py — синтез библиотеки спектров CO для FTIRGAS 22 (прибор 241013) через HITRAN/HAPI.

Запуск (в среде hapi, из папки ____IR_prep):
    python synth_co_library.py

Этапы (каждый печатает, что сделал, и пишет файл в _analysis/):
  1. Аппаратная функция (ILS) из живого слабого спектра — сложение линий CO.         → _analysis/ils_241013.npz
  2. Линии CO из HITRAN (HAPI), все значимые изотопологи, кэш на диске.               → hitran_data/CO_all.*
  3. Сечения поглощения при T и p кюветы (Фойгт).                                    → в памяти
  4. Синтез: пропускание → свёртка с ILS → сетка прибора → поглощённость. Библиотека.   → _analysis/library_CO_241013.npz
  5. Проверка по живым спектрам: концентрация подбором по библиотеке, без градуировки. → _analysis/check_library.csv/.png

Без HAPI (USE_HAPI = False) используется встроенная модель линий CO — только для отладки скрипта.
"""
import os, re, glob, json, datetime
import numpy as np
from scipy.signal import fftconvolve
from scipy.optimize import least_squares
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ============================== КОНФИГУРАЦИЯ ==================================
ROOT = os.path.dirname(os.path.abspath(__file__))
# Корень проекта — папка, в которой лежит "CO_спектры". Ищем вверх от места скрипта, чтобы его можно было
# положить куда угодно внутри ____IR_prep.
while not os.path.isdir(os.path.join(ROOT, "CO_спектры")):
    parent = os.path.dirname(ROOT)
    if parent == ROOT: raise SystemExit("не нашёл папку CO_спектры ни рядом со скриптом, ни выше по дереву")
    ROOT = parent
DIR_LIVE = os.path.join(ROOT, "CO_спектры", "348.1", "CO Эталоны без обрезки")   # живые спектры прибора 241013
DIR_OUT = os.path.join(ROOT, "_analysis"); os.makedirs(DIR_OUT, exist_ok=True)
DIR_HITRAN = os.path.join(ROOT, "hitran_data")

USE_HAPI = True
T_CELL = 463.15            # K  (190 °C, подтверждено ETL)
P_MBAR = 800.0             # мбар абс. (подтверждено ETL)
P_ATM = P_MBAR / 1013.25
L_CM = 480.0               # длина пути, см (PATH LENGTH в заголовке = 4,8 м)
M_CO = 28.010              # г/моль
VM_NU = 22.414             # л/моль при н.у. (0 °C, 101,325 кПа) — единицы ПГС Заказчика
kB = 1.380649e-23

ILS_FILE = "CO_16.spe"     # слабый живой спектр для ILS: линии не насыщены (τ_max ≈ 0,27), SNR ≈ 150
WIN = (1980.0, 2260.0)     # рабочее окно CO, см⁻¹ (вся полоса 1-0 с краями)
HR_STEP = 0.005            # шаг тонкой сетки, см⁻¹ (лоренцева полуширина CO при 0,79 атм и 463 K ≈ 0,035 → 7 точек на полуширину)
PAD = 15.0                 # запас по краям окна для свёртки, см⁻¹
LIB_LEVELS = np.unique(np.concatenate([
    [0.0], np.geomspace(5, 13000, 48),                      # сетка библиотеки, мг/м³ при н.у.
    [10, 16, 24, 40, 64, 100, 160, 240, 320, 480, 640, 1000, 1600, 2000, 3200, 4000, 5600, 6400, 8000, 9600, 11200]]))

def mgm3_to_ppm(c): return c * VM_NU / M_CO            # мг/м³ (н.у.) → ppm (мольная доля ×1e6); 10 мг/м³ = 8,0 ppm
N_TOTAL = P_ATM * 101325 / (kB * T_CELL) * 1e-6          # молекул/см³ в кювете: 1,25e19

# ============================== ЗАГРУЗЧИК .spe ================================
_KEY = b"##$YDATA=SINGLE(Y..Y)\r\n"
def read_spe(path):
    raw = open(path, "rb").read(); i0 = raw.index(_KEY) + len(_KEY)
    meta = {k.strip(): v.strip() for k, v in re.findall(r"##\$?([^=\r\n]+)=([^\r\n]*)", raw[:i0].decode("cp1251", "replace"))}
    n = int(meta["NPOINTS"]); y = np.frombuffer(raw[i0:i0 + 4 * n], dtype="<f4").astype(float)
    x = np.linspace(float(meta["FIRSTX"]), float(meta["LASTX"]), n)
    return x, y, meta

def noise_of(x, y, lo=2450, hi=2550):
    m = (x > lo) & (x < hi); return np.diff(y[m]).std() / np.sqrt(2)

def live_level(fname):
    """CO_480.spe → 480.0 (мг/м³ при н.у.)"""
    return float(re.search(r"CO_(\d+)", os.path.basename(fname)).group(1))

# ============================== ЭТАП 1: ILS ====================================
# Идея: при малой концентрации линии CO (собственная ширина ~0,07 см⁻¹) много уже ILS (~0,7), поэтому
# каждая измеренная линия ≈ ILS. Центры 43 линий ложатся на сетку прибора (шаг 0,241) в разной фазе —
# сложив их все с нормировкой на площадь, получаем ILS с шагом 0,02 вместо 0,241.
# Складываем не поглощённость A, а поглощение 1 − T = 1 − 10^(−A): именно оно линейно сворачивается с ILS.
NU0, B0, B1, D0, D1 = 2143.2712, 1.922529, 1.905026, 6.1216e-6, 6.1097e-6     # 12C16O, полоса 1-0
def co_line_centers(jmax=30):
    E0 = lambda J: B0 * J * (J + 1) - D0 * (J * (J + 1)) ** 2
    E1 = lambda J: B1 * J * (J + 1) - D1 * (J * (J + 1)) ** 2
    J = np.arange(0, jmax + 1)
    return np.concatenate([NU0 + E1(J + 1) - E0(J), NU0 + E1(J[1:] - 1) - E0(J[1:])])

def measure_ils(path, half=1.9, step=0.02, gamma_L=0.035, plot=True):
    x, A, meta = read_spe(path)
    y = 1 - 10.0 ** (-A)                                   # поглощение, линейно по ILS
    # 1a. общий сдвиг шкалы прибора по положению максимумов (парабола по 3 точкам)
    cen_m, cen_t = [], []
    for c in co_line_centers():
        m = (x > c - half) & (x < c + half); xx, yy = x[m], y[m]
        if yy.max() < 0.006: continue
        i = np.argmax(yy)
        if i in (0, len(yy) - 1): continue
        a_, b_, _ = np.polyfit(xx[i - 1:i + 2] - xx[i], yy[i - 1:i + 2], 2)
        cen_m.append(xx[i] - b_ / (2 * a_)); cen_t.append(c)
    shift = np.polyfit(cen_t, np.array(cen_m) - np.array(cen_t), 1)   # сдвиг линейный по ν
    # 1b. сложение профилей
    dx, py, w, n_lines = [], [], [], 0
    for c in co_line_centers():
        cc = c + np.polyval(shift, c)
        m = (x > cc - half) & (x < cc + half); xx, yy = x[m], y[m]
        if yy.max() < 0.006: continue
        bl = np.polyfit(np.r_[xx[:3], xx[-3:]], np.r_[yy[:3], yy[-3:]], 1); yb = yy - np.polyval(bl, xx)
        area = np.trapezoid(yb, xx)
        if area <= 0: continue
        dx.append(xx - cc); py.append(yb / area); w.append(np.full(len(xx), area)); n_lines += 1
    dx, py, w = map(np.concatenate, (dx, py, w))
    edges = np.arange(-half, half + step, step); cen = edges[:-1] + step / 2
    idx = np.digitize(dx, edges) - 1; ok = (idx >= 0) & (idx < len(cen))
    num = np.bincount(idx[ok], weights=(py * w)[ok], minlength=len(cen)); den = np.bincount(idx[ok], weights=w[ok], minlength=len(cen))
    prof = np.where(den > 0, num / np.maximum(den, 1e-30), 0.0)
    prof -= np.median(np.r_[prof[:10], prof[-10:]]); prof = np.clip(prof, 0, None); prof /= np.trapezoid(prof, cen)
    # 1c. вычитаем собственную (лоренцеву) ширину линии: в δ-пространстве делим на exp(−2π γ δ),
    #     иначе лоренц попадёт в ядро и при синтезе будет учтён дважды. Поправка ~2 % ширины.
    xk = np.arange(-6, 6, HR_STEP)
    k_raw = np.interp(xk, cen, prof, left=0, right=0)
    delta = np.fft.rfftfreq(len(xk), d=HR_STEP); K = np.fft.rfft(np.fft.ifftshift(k_raw))
    corr = np.exp(2 * np.pi * gamma_L * delta) * np.exp(-(np.clip(delta - 1.5, 0, None) / 0.3) ** 2)   # делим + плавно гасим δ > 1,5 см (там уже шум)
    k = np.fft.fftshift(np.fft.irfft(K * corr, n=len(xk))); k = np.clip(k, 0, None); k /= k.sum()
    half_max = xk[k >= k.max() / 2]; fwhm = half_max.max() - half_max.min()
    cog = np.sum(xk * k)
    print(f"[1] ILS из {os.path.basename(path)}: линий {n_lines}, FWHM {fwhm:.3f} см⁻¹, центр тяжести {cog:+.3f} см⁻¹, "
          f"сдвиг шкалы прибора {np.polyval(shift, 2143):+.3f} см⁻¹ на 2143")
    np.savez(os.path.join(DIR_OUT, "ils_241013.npz"), xk=xk, k=k, prof_raw=prof, cen=cen, fwhm=fwhm, shift=shift,
             source=os.path.basename(path), instrument=meta.get("SPECTROMETER/DATA SYSTEM", ""), date=meta.get("DATE", ""))
    if plot:
        fig, ax = plt.subplots(figsize=(7, 4)); ax.scatter(dx, py, s=4, c="0.6", label=f"точки {n_lines} линий")
        ax.plot(xk, k / HR_STEP, "r", lw=1.3, label=f"ILS, FWHM {fwhm:.2f}"); ax.set_xlim(-2, 2); ax.set_xlabel("см⁻¹"); ax.legend()
        ax.set_title(f"Аппаратная функция, {os.path.basename(path)}"); fig.tight_layout(); fig.savefig(os.path.join(DIR_OUT, "ils_241013.png"), dpi=130); plt.close(fig)
    return xk, k, shift

# ============================== ЭТАП 2–3: ЛИНИИ И СЕЧЕНИЯ =====================
# HAPI: берём все изотопологи CO, которые видны при 11200 мг/м³. 13C16O (1,1 %) при τ_12CO ≈ 170 даёт τ ≈ 1,9 —
# его полоса сдвинута на −47 см⁻¹ и накладывается на P-ветвь 12CO. Без него синтез наверху диапазона врёт.
# Интенсивности HITRAN уже умножены на природную распространённость, поэтому сечение «CO природного состава»
# = просто сумма по таблице.
def cross_section_hapi(nu_lo, nu_hi):
    import hapi
    hapi.db_begin(DIR_HITRAN)
    table = "CO_all"
    if table not in hapi.tableList():
        # глобальные ID изотопологов CO в HITRAN: 26=12C16O, 27=13C16O, 28=12C18O, 29=12C17O
        hapi.fetch_by_ids(table, [26, 27, 28, 29], nu_lo - 30, nu_hi + 30)
    nlines = hapi.LOCAL_TABLE_CACHE[table]["header"]["number_of_rows"]
    # Diluent: уширение азотом ≈ «air» в HITRAN (разница 1–3 % по ширине, на площадь линии не влияет)
    nu, sig = hapi.absorptionCoefficient_Voigt(SourceTables=table,
                                               Environment={"T": T_CELL, "p": P_ATM},
                                               Diluent={"air": 1.0},
                                               WavenumberRange=(nu_lo, nu_hi), WavenumberStep=HR_STEP,
                                               WavenumberWing=25.0,          # крылья лоренца до 25 см⁻¹ — важно для заполнения между линиями при больших C
                                               IntensityThreshold=1e-28,     # не выбрасывать слабые линии: при 11200 мг/м³ работают именно они
                                               HITRAN_units=True)            # сечение, см²/молекула
    print(f"[2] HITRAN: таблица {table}, {nlines} линий (4 изотополога), {nu_lo}–{nu_hi} см⁻¹")
    print(f"[3] сечения Фойгта при T = {T_CELL} K, p = {P_ATM:.4f} атм, шаг {HR_STEP}; max σ = {sig.max():.2e} см²")
    return nu, sig

def cross_section_builtin(nu_lo, nu_hi):
    """Отладочная модель 12C16O (жёсткий ротатор + D, Больцман, Фойгт). Интенсивности ±10 %, нет 13CO."""
    from scipy.special import wofz
    nu = np.arange(nu_lo, nu_hi, HR_STEP); c2 = 1.4388; kT = T_CELL / c2
    E0 = lambda J: B0 * J * (J + 1) - D0 * (J * (J + 1)) ** 2; E1 = lambda J: B1 * J * (J + 1) - D1 * (J * (J + 1)) ** 2
    J = np.arange(0, 80); Jp = J[1:]
    nuR = NU0 + E1(J + 1) - E0(J); nuP = NU0 + E1(Jp - 1) - E0(Jp)
    wR = (J + 1) * np.exp(-E0(J) / kT) * nuR * (1 - np.exp(-nuR / kT)); wP = Jp * np.exp(-E0(Jp) / kT) * nuP * (1 - np.exp(-nuP / kT))
    lines = np.concatenate([nuP, nuR]); S = 9.8e-18 * np.concatenate([wP, wR]) / (wR.sum() + wP.sum())
    gL = 0.060 * (296 / T_CELL) ** 0.70 * P_ATM; sig = np.zeros_like(nu)
    for n0, sv in zip(lines, S):
        gD = 3.581e-7 * n0 * np.sqrt(T_CELL / M_CO); m = np.abs(nu - n0) < 25
        sg = gD / np.sqrt(2 * np.log(2)); z = (nu[m] - n0 + 1j * gL) / (sg * np.sqrt(2))
        sig[m] += sv * wofz(z).real / (sg * np.sqrt(2 * np.pi))
    print(f"[2-3] ВСТРОЕННАЯ модель CO (отладка, без HAPI): {len(lines)} линий, max σ = {sig.max():.2e} см²")
    return nu, sig

# ============================== ЭТАП 4: СИНТЕЗ ================================
# Порядок принципиален: оптическая плотность → пропускание → свёртка с ILS → сетка прибора → −lg.
# Свёртка пропускания (а не поглощённости) и даёт ту самую нелинейность: чёрная линия шириной 0,9 см⁻¹,
# размазанная ILS 0,7, выглядит как A ≈ 1, а не 70.
def synthesize(c_mgm3, nu_hr, sig, xk, k, nu_inst, shift, L_cm=L_CM):
    x = mgm3_to_ppm(c_mgm3) * 1e-6                          # мольная доля
    tau = sig * N_TOTAL * x * L_cm                           # оптическая плотность на тонкой сетке
    T = np.exp(-tau)
    Tc = fftconvolve(T, k, mode="same")                      # свёртка с ILS (k нормировано на сумму = 1)
    # Сетка прибора + измеренный сдвиг шкалы: живые линии стоят на theory + shift(ν), поэтому модель,
    # построенную на теоретических положениях, читаем в точках ν − shift(ν). Без этого остаток в 2 раза выше шума.
    Ti = np.interp(nu_inst - np.polyval(shift, nu_inst), nu_hr, Tc)
    return -np.log10(np.clip(Ti, 1e-12, None))

def build_library(nu_hr, sig, xk, k, nu_inst, shift):
    lib = np.array([synthesize(c, nu_hr, sig, xk, k, nu_inst, shift) for c in LIB_LEVELS])
    passport = dict(created=datetime.datetime.now().isoformat(timespec="minutes"), instrument="241013",
                    T_K=T_CELL, p_mbar=P_MBAR, L_cm=L_CM, units="мг/м³ при н.у. (0 °C, 101,325 кПа)",
                    lines="HITRAN via HAPI, CO iso 26-29, Voigt, Diluent air" if USE_HAPI else "builtin 12C16O model (DEBUG)",
                    ils="ils_241013.npz", shift_cm1_at_2143=round(float(np.polyval(shift, 2143)), 4), hr_step=HR_STEP, window=WIN, n_levels=len(LIB_LEVELS))
    np.savez(os.path.join(DIR_OUT, "library_CO_241013.npz"), levels=LIB_LEVELS, nu=nu_inst, A=lib, passport=json.dumps(passport, ensure_ascii=False))
    print(f"[4] библиотека: {len(LIB_LEVELS)} уровней 0–{LIB_LEVELS.max():.0f} мг/м³, {len(nu_inst)} точек на сетке прибора → library_CO_241013.npz")
    return lib, passport

# ============================== ЭТАП 5: ПРОВЕРКА ПО ЖИВЫМ ======================
# Для каждого живого спектра подбираем концентрацию и базовую (полином 2-й степени) так, чтобы
# синтетический спектр из библиотеки (интерполяция по C) совпал с измеренным. Градуировки здесь ещё нет:
# это чистый тест «насколько синтез похож на прибор», и отношение найдено/введено = масштабный коэффициент.
def lib_interp(lib, levels, c):
    c = np.clip(c, levels[0], levels[-1]); i = np.searchsorted(levels, c); i = np.clip(i, 1, len(levels) - 1)
    t = (c - levels[i - 1]) / (levels[i] - levels[i - 1]); return (1 - t) * lib[i - 1] + t * lib[i]

def fit_live(A_meas, nu_inst, lib, levels, c0):
    xw = (nu_inst - nu_inst.mean()) / (nu_inst.max() - nu_inst.min())
    def resid(p): return lib_interp(lib, levels, p[0]) + p[1] + p[2] * xw + p[3] * xw ** 2 - A_meas
    best = None
    starts = [min(max(s, 1e-3), levels[-1] * 0.99) for s in (c0 * 0.7, c0, c0 * 1.4)]   # старты внутри границ библиотеки
    for start in starts:                                     # несколько стартов: функция по C нелинейна
        r = least_squares(resid, [start, 0, 0, 0], bounds=([0, -1, -1, -1], [levels[-1], 1, 1, 1]), x_scale=[c0, 1e-3, 1e-3, 1e-3])
        if best is None or r.cost < best.cost: best = r
    return best.x, np.sqrt(np.mean(best.fun ** 2)), best.fun

def check_against_live(lib, levels, nu_inst):
    rows, fig = [], plt.figure(figsize=(13, 8)); gs = fig.add_gridspec(2, 2)
    ax1, ax2, ax3 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
    files = sorted(glob.glob(os.path.join(DIR_LIVE, "CO_*.spe")), key=live_level)
    for f in files:
        x, A, meta = read_spe(f); m = (x > WIN[0]) & (x < WIN[1]); c_nom = live_level(f)
        p, rms, res = fit_live(A[m], nu_inst, lib, levels, c_nom); noise = noise_of(x, A)
        rows.append((os.path.basename(f), c_nom, p[0], p[0] / c_nom, rms, noise, int(meta["NSCANS"])))
        ax3.plot(nu_inst, res + 0.02 * np.log10(c_nom), lw=0.4)
    ratio = np.array([r[3] for r in rows]); cn = np.array([r[1] for r in rows])
    ax1.semilogx(cn, ratio, "o-"); ax1.axhline(1, color="k", lw=0.5); ax1.axhspan(0.97, 1.03, color="g", alpha=0.15, label="±3 %")
    ax1.set_xlabel("введено, мг/м³"); ax1.set_ylabel("найдено / введено"); ax1.set_title("масштабный коэффициент по уровням (до привязки)"); ax1.legend()
    ax2.loglog(cn, [r[4] for r in rows], "o-", label="RMS остатка"); ax2.loglog(cn, [r[5] for r in rows], "s--", label="шум спектра"); ax2.legend(); ax2.set_xlabel("введено, мг/м³"); ax2.set_title("остаток синтез − живой")
    ax3.set_title("остатки по окну (сдвинуты по lg C)"); ax3.set_xlabel("см⁻¹")
    fig.tight_layout(); fig.savefig(os.path.join(DIR_OUT, "check_library.png"), dpi=130); plt.close(fig)
    with open(os.path.join(DIR_OUT, "check_library.csv"), "w", encoding="utf-8") as fh:
        fh.write("file;nominal_mgm3;found_mgm3;ratio;rms;noise;nscans\n")
        for r in rows: fh.write(";".join(str(v) for v in r) + "\n")
    print("[5] проверка по живым спектрам (без градуировки):")
    print(f"    {'файл':14s} {'введено':>8s} {'найдено':>9s} {'отн.':>7s} {'RMS':>8s} {'шум':>8s}")
    for r in rows: print(f"    {r[0]:14s} {r[1]:8.0f} {r[2]:9.1f} {r[3]:7.3f} {r[4]:8.1e} {r[5]:8.1e}")
    med = np.median(ratio); print(f"    медиана найдено/введено = {med:.4f}; разброс по уровням {100*(ratio.max()-ratio.min())/med:.1f} % → "
                                  f"{'форма воспроизводится, масштаб один на все уровни' if (ratio.max()-ratio.min())/med < 0.06 else 'масштаб гуляет по уровням — искать причину (ILS? изотопологи? T?)'}")
    return rows

# ============================== MAIN ==========================================
if __name__ == "__main__":
    print(f"кювета: T = {T_CELL} K, p = {P_ATM:.4f} атм, L = {L_CM} см; N = {N_TOTAL:.3e} молекул/см³; 10 мг/м³ = {mgm3_to_ppm(10):.2f} ppm")
    xk, k, shift = measure_ils(os.path.join(DIR_LIVE, ILS_FILE))
    x_inst, _, _ = read_spe(os.path.join(DIR_LIVE, ILS_FILE)); nu_inst = x_inst[(x_inst > WIN[0]) & (x_inst < WIN[1])]
    nu_hr, sig = (cross_section_hapi if USE_HAPI else cross_section_builtin)(WIN[0] - PAD, WIN[1] + PAD)
    lib, passport = build_library(nu_hr, sig, xk, k, nu_inst, shift)
    rows = check_against_live(lib, LIB_LEVELS, nu_inst)
    print("паспорт библиотеки:", json.dumps(passport, ensure_ascii=False))
