"""Microgrid energy dispatch for an Egyptian factory (Arabic / English).

Same LP as the Colab notebook, with Egyptian data: EGP prices, EgyptERA
industrial tariff by voltage level, Egyptian diesel price, a Nile Delta solar
profile and a two-shift factory load. Run:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import linprog

st.set_page_config(page_title="Microgrid dispatch", page_icon="⚡", layout="wide")

# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
T = 24
HOURS = np.arange(T)
ETA_C, ETA_D = 0.95, 0.95

# Illustrative two-shift factory (kW). Replace with real meter data via upload.
DEMAND = np.array([220, 215, 210, 210, 215, 230, 350, 480, 540, 560, 565, 560,
                   520, 550, 555, 545, 540, 530, 520, 515, 505, 480, 380, 280], float)

# Approximate Nile Delta (Tanta) PV profile: (sunrise, sunset, kWh/kWp/day), local clock.
SEASONS = {"summer": (6, 20, 6.4), "winter": (7, 17, 3.7), "mid": (6, 19, 5.4)}

# EgyptERA industrial tariff from April 2026, EGP per kWh by connection voltage.
VOLT = {"lv": 2.74, "mv": 2.55, "hv": 2.05, "ehv": 1.89}

C_SOLAR, C_GRID, C_DIESEL, C_BATT = "#f5b301", "#4a7bd0", "#7a7a7a", "#3aa36b"


def solar_profile(season, kwp):
    rise, sset, daily = SEASONS[season]
    h = HOURS + 0.5
    inside = (h > rise) & (h < sset)
    shape = np.where(inside, np.clip(np.sin(np.pi * (h - rise) / (sset - rise)), 0, None) ** 1.5, 0.0)
    return kwp * daily * shape / shape.sum()


def make_price(base, tou, peak_start, mult, n_peak=4):
    """Flat tariff, or a 4-hour peak window whose mean price stays equal to `base`."""
    p = np.full(T, float(base))
    if tou:
        p[:] = base * (T - n_peak * mult) / (T - n_peak)
        for i in range(n_peak):
            p[(peak_start + i) % T] = base * mult
    return p


# ----------------------------------------------------------------------------
# LP model (same as the notebook, parameterised)
# ----------------------------------------------------------------------------
def solve(demand, solar, price, diesel_cost, batt_wear,
          g_max, dg_max, cap, p_max, battery=True):
    soc_min, soc_0 = 0.20 * cap, 0.50 * cap
    iG, iD, iS, iC, iX, iE = 0, T, 2 * T, 3 * T, 4 * T, 5 * T
    N = 5 * T + (T + 1)

    c = np.zeros(N)
    c[iG:iG + T] = price
    c[iD:iD + T] = diesel_cost
    c[iC:iC + T] = batt_wear / 2
    c[iX:iX + T] = batt_wear / 2

    A_eq, b_eq = [], []
    for t in range(T):
        r = np.zeros(N)
        r[iG + t] = r[iD + t] = r[iS + t] = r[iX + t] = 1
        r[iC + t] = -1
        A_eq.append(r); b_eq.append(demand[t])
        r = np.zeros(N)
        r[iE + t + 1] = 1; r[iE + t] = -1
        r[iC + t] = -ETA_C; r[iX + t] = 1 / ETA_D
        A_eq.append(r); b_eq.append(0)
    r = np.zeros(N); r[iE] = 1
    A_eq.append(r); b_eq.append(soc_0)

    r = np.zeros(N); r[iE + T] = -1
    A_ub, b_ub = [r], [-soc_0]

    pb = (0, p_max) if (battery and cap > 0) else (0, 0)
    bounds = ([(0, g_max)] * T + [(0, dg_max)] * T + [(0, solar[t]) for t in range(T)]
              + [pb] * T + [pb] * T + [(soc_min, cap)] * (T + 1))

    res = linprog(c, A_ub=np.array(A_ub), b_ub=b_ub, A_eq=np.array(A_eq),
                  b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        return None
    x = res.x
    return dict(cost=res.fun, g=x[iG:iG + T], d=x[iD:iD + T], s=x[iS:iS + T],
                ch=x[iC:iC + T], dis=x[iX:iX + T], soc=x[iE:iE + T + 1])


# ----------------------------------------------------------------------------
# Text (English / Arabic)
# ----------------------------------------------------------------------------
S = {
    "en": dict(
        title="Microgrid energy dispatch: Egyptian factory",
        subtitle="The cheapest 24-hour plan for meeting a factory's demand with rooftop solar, a "
                 "battery, the Egyptian grid and a backup diesel generator. All prices are in "
                 "Egyptian pounds (EGP). Change a setting on the left and the plan re-solves instantly.",
        settings="Settings", reset="Reset to defaults", language="Language / اللغة",
        sec_factory="Factory", demand_pct="Demand (% of baseline)",
        upload="Upload hourly demand (CSV, 24 values in kW)",
        upload_ok="Using your uploaded demand profile.",
        upload_bad="The file must contain exactly 24 numbers (one per hour). Using the default factory profile.",
        sec_pv="Solar (PV)", pv_kwp="Installed capacity (kWp)", season="Season",
        season_names=dict(summer="Summer (June)", winter="Winter (December)", mid="Spring / autumn"),
        sec_batt="Battery", cap="Capacity (kWh)", p_max="Charge / discharge power (kW)",
        advanced="Advanced", wear="Wear cost (EGP per kWh of throughput)",
        sec_dg="Diesel generator", dg_max="Capacity (kW)", diesel_l="Diesel price (EGP per litre)",
        sfc="Fuel use (litres per kWh)", dg_cost="Fuel cost: {:.2f} EGP per kWh",
        sec_grid="Utility grid", volt="Connection voltage (EgyptERA tariff, EGP per kWh)",
        volt_names=dict(lv="Low voltage (380 V)", mv="Medium voltage (11–22 kV)",
                        hv="High voltage (33–66 kV)", ehv="Extra-high voltage (132–220 kV)"),
        g_max="Import limit (kW)", tou="Time-of-use scenario (what-if)",
        tou_help="Official industrial rates are a flat price per kWh. This switch tests a "
                 "4-hour evening peak window instead.",
        peak_start="Peak window starts at (hour)", peak_mult="Peak price multiplier",
        infeasible="No feasible schedule: the grid limit and generator capacity can't cover "
                   "demand in some hours. Raise the grid import limit or diesel capacity, or lower demand.",
        k_cost="Daily cost", k_grid="Grid", k_diesel="Diesel", k_solar="Solar used",
        vs_nobat="{} vs no battery", same_nobat="same as no battery",
        nobat_infeasible="no-battery case infeasible", of_avail="of {:,.0f} kWh available",
        batt_line="The battery charges during **{c}** and discharges during **{d}**.",
        batt_unused="The battery isn't used in this scenario.",
        flat_note="With a flat tariff every hour costs the same, so the exact discharge hours are one of several equally cheap options. What matters is how much surplus solar the battery captures.",
        gridonly="Grid-only cost (no solar, no battery): **{g}**. Solar and battery together "
                 "save **{s}** per day ({p:.1f}%).",
        tabs=["Schedule", "What-if sweeps", "Hourly data", "Sources and assumptions"],
        ch_title="Where each hour's energy comes from", n_solar="Solar", n_grid="Grid",
        n_diesel="Diesel", n_dis="Battery discharge", n_dem="Demand + battery charging",
        y_kwh="kWh per hour", soc_title="Battery state of charge", soc_min="Minimum (20%)",
        capacity="Capacity", y_kwh2="kWh", x_hour="Hour of day",
        tar_title="Grid tariff vs diesel cost", y_price="EGP per kWh",
        n_tariff="Grid tariff", n_dcost="Diesel cost",
        sweep_cap="Each chart changes one setting and keeps the rest as set in the sidebar. "
                  "Gaps mean no feasible schedule exists.",
        sw_batt="Battery capacity", sw_pv="Solar capacity", sw_grid="Grid import limit",
        sw_tou="Evening peak price multiplier (time-of-use)",
        x_batt="Battery capacity (kWh)", x_pv="Solar capacity (kWp)",
        x_grid="Grid import limit (kW)", x_tou="Peak price multiplier (1.0 = flat tariff)",
        w_batt="With battery", n_batt="No battery", y_cost="Daily cost (EGP)",
        cols=["Hour", "Demand (kWh)", "Solar available (kWh)", "Solar used (kWh)", "Grid (kWh)",
              "Diesel (kWh)", "Battery charge (kWh)", "Battery discharge (kWh)",
              "Battery level at end of hour (kWh)", "Grid price (EGP/kWh)"],
        download="Download schedule as CSV", unit=" EGP",
        sources="""
**Grid tariff.** EgyptERA industrial tariff effective April 2026, quoted per kWh by connection voltage: 274 piastres (low), 255 (medium), 205 (high) and 189 (extra-high). The published rates are flat, so the base case has no peak pricing.

**Time-of-use scenario.** An optional what-if, not the official tariff. It uses a 4-hour peak window and keeps the daily average price equal to the flat tariff. The default multiplier of 1.4 is close to the on-peak to average ratio in EgyptERA's 2024 time-of-use table (175.7 / 126.9 piastres per kWh).

**Diesel.** 22.50 EGP per litre, set by Egypt's Automatic Fuel Pricing Committee on 9–10 December 2026. The default fuel use of 0.28 litres per kWh is a typical assumption for a diesel generator, so fuel cost is about 6.30 EGP per kWh.

**Solar.** An approximate Nile Delta (Tanta) daily profile scaled to a typical yield per kWp for each season. Check exact values for your site with PVGIS.

**Factory demand.** An illustrative two-shift factory (about 10,275 kWh per day, peak 565 kW). Upload your own 24 hourly values to replace it.

**Battery.** Same technical assumptions as the notebook: 95% charging and discharging efficiency, 20% minimum charge, 50% starting charge, and the day must end at least as full as it started.

Prices change often. Update the sidebar values if a newer tariff or fuel price applies.
"""),
    "ar": dict(
        title="جدولة الطاقة في الشبكة المصغرة: مصنع في مصر",
        subtitle="أرخص خطة لمدة 24 ساعة لتغطية احتياج المصنع من الكهرباء باستخدام الطاقة الشمسية "
                 "على الأسطح والبطارية والشبكة المصرية ومولد ديزل احتياطي. جميع الأسعار بالجنيه "
                 "المصري. غيّر أي إعداد من القائمة الجانبية وستُحسب الخطة فورًا.",
        settings="الإعدادات", reset="إعادة الضبط", language="Language / اللغة",
        sec_factory="المصنع", demand_pct="الاحتياج (% من الأساس)",
        upload="ارفع احتياج المصنع بالساعة (CSV، 24 قيمة بالك.و)",
        upload_ok="يتم استخدام ملف الاحتياج الذي رفعته.",
        upload_bad="يجب أن يحتوي الملف على 24 رقمًا بالضبط (رقم لكل ساعة). سيتم استخدام الملف الافتراضي للمصنع.",
        sec_pv="الطاقة الشمسية", pv_kwp="السعة المركّبة (ك.و ذروة)", season="الموسم",
        season_names=dict(summer="الصيف (يونيو)", winter="الشتاء (ديسمبر)", mid="الربيع / الخريف"),
        sec_batt="البطارية", cap="السعة (ك.و.س)", p_max="قدرة الشحن / التفريغ (ك.و)",
        advanced="إعدادات متقدمة", wear="تكلفة الاستهلاك (جنيه لكل ك.و.س)",
        sec_dg="مولد الديزل", dg_max="السعة (ك.و)", diesel_l="سعر السولار (جنيه لكل لتر)",
        sfc="استهلاك الوقود (لتر لكل ك.و.س)", dg_cost="تكلفة الوقود: {:.2f} جنيه لكل ك.و.س",
        sec_grid="شبكة الكهرباء", volt="جهد التوصيل (تعريفة جهاز تنظيم مرفق الكهرباء، جنيه لكل ك.و.س)",
        volt_names=dict(lv="جهد منخفض (380 فولت)", mv="جهد متوسط (11–22 ك.ف)",
                        hv="جهد عالٍ (33–66 ك.ف)", ehv="جهد فائق (132–220 ك.ف)"),
        g_max="حد السحب من الشبكة (ك.و)", tou="سيناريو التسعير حسب وقت الاستخدام (افتراضي)",
        tou_help="الأسعار الرسمية للصناعة ثابتة لكل ك.و.س. هذا الخيار يختبر بدلًا من ذلك "
                 "فترة ذروة مسائية مدتها 4 ساعات.",
        peak_start="بداية فترة الذروة (الساعة)", peak_mult="معامل سعر الذروة",
        infeasible="لا توجد جدولة ممكنة: حد الشبكة وسعة المولد لا يكفيان لتغطية الاحتياج في "
                   "بعض الساعات. ارفع حد السحب من الشبكة أو سعة الديزل، أو قلل الاحتياج.",
        k_cost="التكلفة اليومية", k_grid="الشبكة", k_diesel="الديزل", k_solar="الطاقة الشمسية المستخدمة",
        vs_nobat="{} مقارنة بدون بطارية", same_nobat="نفس التكلفة بدون بطارية",
        nobat_infeasible="الحالة بدون بطارية غير ممكنة", of_avail="من {:,.0f} ك.و.س متاحة",
        batt_line="تشحن البطارية خلال **{c}** وتفرغ خلال **{d}**.",
        batt_unused="لا تُستخدم البطارية في هذا السيناريو.",
        flat_note="مع التعريفة الثابتة تتساوى تكلفة كل الساعات، لذلك تكون ساعات التفريغ بالتحديد واحدة من عدة خيارات متساوية في التكلفة. المهم هو كمية الطاقة الشمسية الزائدة التي تلتقطها البطارية.",
        gridonly="التكلفة بالشبكة فقط (بدون طاقة شمسية وبدون بطارية): **{g}**. الطاقة الشمسية "
                 "والبطارية معًا توفران **{s}** يوميًا ({p:.1f}%).",
        tabs=["الجدول", "سيناريوهات", "البيانات بالساعة", "المصادر والافتراضات"],
        ch_title="مصدر الطاقة في كل ساعة", n_solar="شمسية", n_grid="الشبكة",
        n_diesel="ديزل", n_dis="تفريغ البطارية", n_dem="الاحتياج + شحن البطارية",
        y_kwh="ك.و.س لكل ساعة", soc_title="مستوى شحن البطارية", soc_min="الحد الأدنى (20%)",
        capacity="السعة", y_kwh2="ك.و.س", x_hour="ساعة اليوم",
        tar_title="سعر الشبكة مقابل تكلفة الديزل", y_price="جنيه لكل ك.و.س",
        n_tariff="سعر الشبكة", n_dcost="تكلفة الديزل",
        sweep_cap="كل رسم يغيّر إعدادًا واحدًا ويُبقي الباقي كما في القائمة الجانبية. "
                  "الفراغات تعني عدم وجود جدولة ممكنة.",
        sw_batt="سعة البطارية", sw_pv="سعة الطاقة الشمسية", sw_grid="حد السحب من الشبكة",
        sw_tou="معامل سعر الذروة المسائية (حسب وقت الاستخدام)",
        x_batt="سعة البطارية (ك.و.س)", x_pv="سعة الطاقة الشمسية (ك.و ذروة)",
        x_grid="حد السحب من الشبكة (ك.و)", x_tou="معامل سعر الذروة (1.0 = تعريفة ثابتة)",
        w_batt="مع بطارية", n_batt="بدون بطارية", y_cost="التكلفة اليومية (جنيه)",
        cols=["الساعة", "الاحتياج (ك.و.س)", "الشمس المتاحة (ك.و.س)", "الشمس المستخدمة (ك.و.س)",
              "الشبكة (ك.و.س)", "الديزل (ك.و.س)", "شحن البطارية (ك.و.س)",
              "تفريغ البطارية (ك.و.س)", "مستوى البطارية في نهاية الساعة (ك.و.س)",
              "سعر الشبكة (جنيه/ك.و.س)"],
        download="تحميل الجدول بصيغة CSV", unit=" ج.م",
        sources="""
**تعريفة الشبكة.** تعريفة جهاز تنظيم مرفق الكهرباء للصناعة السارية من أبريل 2026، لكل ك.و.س حسب جهد التوصيل: 274 قرشًا (منخفض) و255 (متوسط) و205 (عالٍ) و189 (فائق). الأسعار المنشورة ثابتة، لذلك لا توجد تسعيرة ذروة في الحالة الأساسية.

**سيناريو التسعير حسب وقت الاستخدام.** خيار افتراضي للتجربة وليس التعريفة الرسمية. يستخدم فترة ذروة مدتها 4 ساعات ويُبقي متوسط السعر اليومي مساويًا للتعريفة الثابتة. المعامل الافتراضي 1.4 قريب من نسبة سعر الذروة إلى المتوسط في جدول التسعير حسب وقت الاستخدام لعام 2024 (175.7 / 126.9 قرشًا لكل ك.و.س).

**الديزل.** 22.50 جنيه للتر، حسب لجنة التسعير التلقائي للمنتجات البترولية في 9–10 ديسمبر 2026. استهلاك الوقود الافتراضي 0.28 لتر لكل ك.و.س افتراض شائع لمولدات الديزل، فتكون تكلفة الوقود حوالي 6.30 جنيه لكل ك.و.س.

**الطاقة الشمسية.** منحنى يومي تقريبي لدلتا النيل (طنطا) مضبوط على إنتاج نموذجي لكل ك.و ذروة في كل موسم. تحقق من القيم الدقيقة لموقعك عبر PVGIS.

**احتياج المصنع.** مصنع توضيحي بورديتين (حوالي 10,275 ك.و.س يوميًا وذروة 565 ك.و). ارفع 24 قيمة بالساعة من مصنعك لاستبداله.

**البطارية.** نفس افتراضات الملف الأصلي: كفاءة شحن وتفريغ 95%، حد أدنى للشحن 20%، شحن ابتدائي 50%، ويجب أن ينتهي اليوم بمستوى لا يقل عن بدايته.

الأسعار تتغير كثيرًا. حدّث قيم القائمة الجانبية إذا توفرت تعريفة أو سعر وقود أحدث.
"""),
}

# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
DEFAULTS = dict(demand_pct=100, pv=800, season="summer", cap=1000, p_max=250, wear=0.5,
                dg_max=250, diesel_l=22.5, sfc=0.28, volt="mv", g_max=650,
                tou=False, peak_start=18, peak_mult=1.4)
st.session_state.setdefault("lang", "en")
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def reset_defaults():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


with st.sidebar:
    lang = st.radio("Language / اللغة", ["en", "ar"], horizontal=True, key="lang",
                    format_func=lambda x: {"en": "English", "ar": "العربية"}[x])
    L = S[lang]
    AR = lang == "ar"

    st.header(L["settings"])
    st.button(L["reset"], on_click=reset_defaults)

    st.subheader(L["sec_factory"])
    demand_pct = st.slider(L["demand_pct"], 50, 150, step=5, key="demand_pct")
    up = st.file_uploader(L["upload"], type=["csv"])

    st.subheader(L["sec_pv"])
    pv = st.slider(L["pv_kwp"], 0, 2000, step=50, key="pv")
    season = st.selectbox(L["season"], list(SEASONS), key="season",
                          format_func=lambda k: L["season_names"][k])

    st.subheader(L["sec_batt"])
    cap = st.slider(L["cap"], 0, 3000, step=50, key="cap")
    p_max = st.slider(L["p_max"], 25, 600, step=25, key="p_max")
    with st.expander(L["advanced"]):
        wear = st.slider(L["wear"], 0.0, 5.0, step=0.1, key="wear")

    st.subheader(L["sec_dg"])
    dg_max = st.slider(L["dg_max"], 0, 600, step=25, key="dg_max")
    diesel_l = st.slider(L["diesel_l"], 10.0, 40.0, step=0.5, key="diesel_l")
    sfc = st.slider(L["sfc"], 0.20, 0.40, step=0.01, key="sfc")
    diesel_cost = diesel_l * sfc
    st.caption(L["dg_cost"].format(diesel_cost))

    st.subheader(L["sec_grid"])
    volt = st.selectbox(L["volt"], list(VOLT), key="volt",
                        format_func=lambda k: f"{L['volt_names'][k]}: {VOLT[k]:.2f}")
    g_max = st.slider(L["g_max"], 200, 1500, step=50, key="g_max")
    tou = st.checkbox(L["tou"], key="tou", help=L["tou_help"])
    if tou:
        peak_start = st.slider(L["peak_start"], 0, 23, key="peak_start")
        peak_mult = st.slider(L["peak_mult"], 1.0, 3.0, step=0.1, key="peak_mult")
    else:
        peak_start, peak_mult = st.session_state["peak_start"], st.session_state["peak_mult"]

if AR:
    st.markdown("""<style>
    @import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700&display=swap');
    [data-testid="stMarkdownContainer"], [data-testid="stMetricLabel"],
    [data-testid="stMetricValue"], [data-testid="stMetricDelta"], [data-testid="stCaptionContainer"]
    { direction: rtl; text-align: right; font-family: 'Cairo', sans-serif; }
    [data-baseweb="tab"] p { font-family: 'Cairo', sans-serif; }
    </style>""", unsafe_allow_html=True)

base_demand = DEMAND
if up is not None:
    try:
        raw = pd.read_csv(up, header=None)
        vals = pd.to_numeric(raw.iloc[:, -1], errors="coerce").dropna().to_numpy(float)
        if len(vals) != T:
            raise ValueError
        base_demand = vals
        st.sidebar.success(L["upload_ok"])
    except Exception:
        st.sidebar.error(L["upload_bad"])

demand = base_demand * demand_pct / 100
solar = solar_profile(season, pv)
base_price = VOLT[volt]
price = make_price(base_price, tou, peak_start, peak_mult)

P = dict(demand=demand, solar=solar, price=price, diesel_cost=diesel_cost,
         batt_wear=wear, g_max=g_max, dg_max=dg_max, cap=cap, p_max=p_max)


def run(**override):
    return solve(**{**P, **override})


KWH = " ك.و.س" if AR else " kWh"


def money(x, d=0):
    return f"{x:,.{d}f}{L['unit']}" if AR else f"EGP {x:,.{d}f}"


# ----------------------------------------------------------------------------
# Solve + KPIs
# ----------------------------------------------------------------------------
st.title(L["title"])
st.caption(L["subtitle"])

best = run()
nobat = run(battery=False)
gridonly = run(solar=np.zeros(T), battery=False)

if best is None:
    st.error(L["infeasible"])
    st.stop()


def hour_ranges(mask):
    hrs = [h for h in range(T) if mask[h]]
    if not hrs:
        return None
    groups, start, prev = [], hrs[0], hrs[0]
    for h in hrs[1:]:
        if h != prev + 1:
            groups.append((start, prev)); start = h
        prev = h
    groups.append((start, prev))
    return ", ".join(f"{a:02d}:00–{b + 1:02d}:00" for a, b in groups)


k1, k2, k3, k4 = st.columns(4)
if nobat is not None:
    sav = nobat["cost"] - best["cost"]
    good = sav >= 0.5
    k1.metric(L["k_cost"], money(best["cost"]),
              delta=L["vs_nobat"].format("-" + money(sav)) if good else L["same_nobat"],
              delta_color="inverse" if good else "off")
else:
    k1.metric(L["k_cost"], money(best["cost"]), delta=L["nobat_infeasible"], delta_color="off")
k2.metric(L["k_grid"], money(price @ best["g"]), delta=f"{best['g'].sum():,.0f}{KWH}",
          delta_color="off")
k3.metric(L["k_diesel"], money(diesel_cost * best["d"].sum()),
          delta=f"{best['d'].sum():,.0f}{KWH}", delta_color="off")
k4.metric(L["k_solar"], f"{best['s'].sum():,.0f}{KWH}",
          delta=L["of_avail"].format(solar.sum()), delta_color="off")

charging = hour_ranges(best["ch"] > 1)
discharging = hour_ranges(best["dis"] > 1)
if charging and discharging:
    st.markdown(L["batt_line"].format(c=charging, d=discharging))
    if not tou:
        st.caption(L["flat_note"])
else:
    st.markdown(L["batt_unused"])
if gridonly is not None and gridonly["cost"] > 0:
    tot = gridonly["cost"] - best["cost"]
    st.markdown(L["gridonly"].format(g=money(gridonly["cost"]), s=money(tot),
                                     p=100 * tot / gridonly["cost"]))

# ----------------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------------
tab_plan, tab_sens, tab_data, tab_src = st.tabs(L["tabs"])

with tab_plan:
    x = [f"{h:02d}:00" for h in HOURS]
    fig = go.Figure()
    fig.add_bar(x=x, y=best["s"], name=L["n_solar"], marker_color=C_SOLAR)
    fig.add_bar(x=x, y=best["g"], name=L["n_grid"], marker_color=C_GRID)
    fig.add_bar(x=x, y=best["d"], name=L["n_diesel"], marker_color=C_DIESEL)
    fig.add_bar(x=x, y=best["dis"], name=L["n_dis"], marker_color=C_BATT)
    fig.add_scatter(x=x, y=demand + best["ch"], name=L["n_dem"], mode="lines",
                    line=dict(color="black", dash="dash", width=2))
    fig.update_layout(barmode="stack", height=420, margin=dict(t=40, b=10, l=10, r=10),
                      title=L["ch_title"], yaxis_title=L["y_kwh"],
                      legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(fig, width="stretch")

    left, right = st.columns(2)
    with left:
        f2 = go.Figure()
        f2.add_scatter(x=list(range(T + 1)), y=best["soc"], mode="lines+markers",
                       line=dict(color=C_BATT, width=3))
        f2.add_hline(y=0.2 * cap, line_dash="dot", line_color="#c0392b",
                     annotation_text=L["soc_min"], annotation_position="bottom right")
        f2.add_hline(y=cap, line_dash="dot", line_color="#c0392b",
                     annotation_text=L["capacity"], annotation_position="top right")
        f2.update_layout(height=320, margin=dict(t=40, b=10, l=10, r=10),
                         title=L["soc_title"], yaxis_title=L["y_kwh2"],
                         xaxis_title=L["x_hour"], showlegend=False)
        st.plotly_chart(f2, width="stretch")
    with right:
        f3 = go.Figure()
        f3.add_scatter(x=list(HOURS), y=price, mode="lines", line_shape="hv",
                       line=dict(color=C_GRID, width=3), name=L["n_tariff"])
        f3.add_hline(y=diesel_cost, line_dash="dash", line_color=C_DIESEL,
                     annotation_text=L["n_dcost"], annotation_position="top left")
        f3.update_layout(height=320, margin=dict(t=40, b=10, l=10, r=10),
                         title=L["tar_title"], yaxis_title=L["y_price"],
                         xaxis_title=L["x_hour"], showlegend=False,
                         yaxis_range=[0, max(diesel_cost, price.max()) * 1.15])
        st.plotly_chart(f3, width="stretch")


def sweep_chart(title, xs, series, xtitle):
    fig = go.Figure()
    for name, ys, color in series:
        fig.add_scatter(x=xs, y=[np.nan if v is None else v for v in ys],
                        mode="lines+markers", name=name, line=dict(color=color, width=3))
    fig.update_layout(height=320, title=title, xaxis_title=xtitle, yaxis_title=L["y_cost"],
                      margin=dict(t=40, b=10, l=10, r=10), legend=dict(orientation="h", y=-0.3))
    return fig


def cost_of(r):
    return None if r is None else r["cost"]


with tab_sens:
    st.caption(L["sweep_cap"])
    c1, c2 = st.columns(2)
    with c1:
        caps = [0, 250, 500, 750, 1000, 1500, 2000, 3000]
        st.plotly_chart(sweep_chart(
            L["sw_batt"], caps,
            [(L["w_batt"], [cost_of(run(cap=c)) for c in caps], C_BATT)], L["x_batt"]),
            width="stretch")
    with c2:
        pvs = [0, 200, 400, 600, 800, 1000, 1200, 1500]
        st.plotly_chart(sweep_chart(
            L["sw_pv"], pvs,
            [(L["w_batt"], [cost_of(run(solar=solar_profile(season, v))) for v in pvs], C_BATT),
             (L["n_batt"], [cost_of(run(solar=solar_profile(season, v), battery=False))
                            for v in pvs], C_DIESEL)], L["x_pv"]), width="stretch")
    c3, c4 = st.columns(2)
    with c3:
        gl = list(range(300, 901, 100))
        st.plotly_chart(sweep_chart(
            L["sw_grid"], gl,
            [(L["w_batt"], [cost_of(run(g_max=g)) for g in gl], C_BATT),
             (L["n_batt"], [cost_of(run(g_max=g, battery=False)) for g in gl], C_DIESEL)],
            L["x_grid"]), width="stretch")
    with c4:
        ms = [1.0, 1.2, 1.4, 1.6, 2.0, 2.5, 3.0]
        pr = [make_price(base_price, True, peak_start, m) for m in ms]
        st.plotly_chart(sweep_chart(
            L["sw_tou"], ms,
            [(L["w_batt"], [cost_of(run(price=p)) for p in pr], C_BATT),
             (L["n_batt"], [cost_of(run(price=p, battery=False)) for p in pr], C_DIESEL)],
            L["x_tou"]), width="stretch")

with tab_data:
    df = pd.DataFrame({
        L["cols"][0]: [f"{h:02d}:00" for h in HOURS],
        L["cols"][1]: demand, L["cols"][2]: solar, L["cols"][3]: best["s"],
        L["cols"][4]: best["g"], L["cols"][5]: best["d"], L["cols"][6]: best["ch"],
        L["cols"][7]: best["dis"], L["cols"][8]: best["soc"][1:], L["cols"][9]: price,
    }).round(2)
    st.dataframe(df, hide_index=True)
    st.download_button(L["download"], df.to_csv(index=False, encoding="utf-8-sig"),
                       file_name="dispatch_schedule.csv", mime="text/csv")

with tab_src:
    st.markdown(L["sources"])
