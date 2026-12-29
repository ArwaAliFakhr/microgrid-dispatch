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

# Daylight window (sunrise, sunset, local clock) and seasonal factor on the average daily yield.
SEASONS = {"summer": (6, 20, 1.25), "mid": (6, 19, 1.05), "winter": (7, 17, 0.70)}

# Annual PV yield (kWh per kWp per year). Cairo region 1,750 is the anchor; Alexandria and
# Aswan are scaled with NASA POWER-based ratios; the other cities are interpolated estimates.
CITIES = {"ramadan": 1750, "october": 1750, "sadat": 1740, "mahalla": 1740,
          "borg": 1715, "sokhna": 1800, "assiut": 1850, "aswan": 1945}

DIESEL_EF = 2.689  # kg CO2 per litre of diesel

# EgyptERA industrial tariff from April 2026, EGP per kWh by connection voltage.
VOLT = {"lv": 2.74, "mv": 2.55, "hv": 2.05, "ehv": 1.89}

C_SOLAR, C_GRID, C_DIESEL, C_BATT = "#f5b301", "#4a7bd0", "#7a7a7a", "#3aa36b"


def solar_profile(season, kwp, annual_yield):
    rise, sset, factor = SEASONS[season]
    daily = annual_yield / 365 * factor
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
        sec_loc="Location", city="Industrial city",
        city_names=dict(ramadan="10th of Ramadan City (Sharqia)", october="6th of October City (Giza)",
                        sadat="Sadat City (Menoufia)", mahalla="El Mahalla El Kubra (Gharbia)",
                        borg="Borg El Arab (Alexandria)", sokhna="Ain Sokhna (Suez)",
                        assiut="Assiut Industrial Zone", aswan="Aswan"),
        yield_cap="Solar yield here: {:,.0f} kWh per kWp per year",
        sec_inv="Investment", pv_capex="Solar cost (EGP per kWp)", batt_capex="Battery cost (EGP per kWh)",
        life="Analysis period (years)", sec_co2="Emissions", ef="Grid emission factor (kg CO₂ per kWh)",
        k_payback="Simple payback", k_annual="Annual saving", k_co2="CO₂ avoided per year",
        k_roi="Return over {} years", years="{:.1f} years", never="more than {} years",
        co2_delta="{:.1f}% of grid-only emissions", inv_head="Investment and payback",
        co2_head="Carbon emissions",
        pay_cols=["Component", "Investment (EGP)", "Annual saving (EGP)", "Simple payback"],
        comp_solar="Solar", comp_batt="Battery", comp_total="Solar and battery",
        cash_title="Cumulative net cash flow", x_years="Years", y_cum="Cumulative net cash (EGP)",
        co2_title="Annual CO₂ emissions", y_tonnes="Tonnes of CO₂ per year",
        co2_cases=["Grid only", "Solar, no battery", "Solar and battery"],
        co2_line="Solar and battery avoid **{t:,.0f} tonnes** of CO₂ per year ({p:.1f}% of the grid-only emissions).",
        inv_note="Annual figures average three representative days (summer, spring and autumn, winter), "
                 "each counted for a third of the year. Simple payback ignores financing, tariff increases, "
                 "maintenance and battery replacement.",
        batt_never="With the current tariff the battery does not pay for itself within the analysis period. "
                   "Try the time-of-use scenario, a weaker grid limit or a bigger solar plant.",
        na="Annual results are not available for these settings.",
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
        tabs=["Schedule", "Investment and CO₂", "What-if sweeps", "Hourly data", "Sources and assumptions"],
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

**Solar and location.** Annual yields are in kWh per kWp per year. The Cairo-region value of 1,750 sits inside the 1,600–1,850 range reported for rooftop plants around Greater Cairo, and is used for 10th of Ramadan and 6th of October. Alexandria (1,715) and Aswan (1,945) are scaled from NASA POWER-based ratios of about −2% and +11% against Cairo. Sadat City, El Mahalla, Ain Sokhna and Assiut are interpolated estimates. Seasonal days apply factors of 1.25 (summer), 1.05 (spring and autumn) and 0.70 (winter) to the average daily yield. Check exact values for your site with PVGIS.

**Investment.** The default solar cost of EGP 25,000 per kWp is the middle of the EGP 20,000–30,000 per kW range reported in 2026 for industrial rooftop plants of 500 kW and above. The battery default of EGP 10,000 per kWh is about $185 per kWh, near the low end of the $180–300 per kWh reported for installed commercial LFP systems. Both depend on the exchange rate, so replace them with a real quotation.

**Emissions.** Grid factor 0.559 kg CO₂e per kWh, the 2025 grid average for Egypt from Ember. A 2023 UNFCCC-based national value is 0.533. Diesel is 2.689 kg CO₂ per litre, which at 0.28 litres per kWh is about 0.75 kg per kWh.

**Payback.** Simple payback is the investment divided by the annual saving compared with buying everything from the grid.

**Factory demand.** An illustrative two-shift factory (about 10,275 kWh per day, peak 565 kW). Upload your own 24 hourly values to replace it.

**Battery.** Same technical assumptions as the notebook: 95% charging and discharging efficiency, 20% minimum charge, 50% starting charge, and the day must end at least as full as it started.

Prices change often. Update the sidebar values if a newer tariff or fuel price applies.
"""),
    "ar": dict(
        title="جدولة الطاقة في الشبكة المصغرة: مصنع في مصر",
        subtitle="أرخص خطة لمدة 24 ساعة لتغطية احتياج المصنع من الكهرباء باستخدام الطاقة الشمسية "
                 "على الأسطح والبطارية والشبكة المصرية ومولد ديزل احتياطي. جميع الأسعار بالجنيه "
                 "المصري. غيّر أي إعداد من القائمة الجانبية وستُحسب الخطة فورًا.",
        sec_loc="الموقع", city="المدينة الصناعية",
        city_names=dict(ramadan="مدينة العاشر من رمضان (الشرقية)", october="مدينة 6 أكتوبر (الجيزة)",
                        sadat="مدينة السادات (المنوفية)", mahalla="المحلة الكبرى (الغربية)",
                        borg="برج العرب (الإسكندرية)", sokhna="العين السخنة (السويس)",
                        assiut="المنطقة الصناعية بأسيوط", aswan="أسوان"),
        yield_cap="إنتاج الطاقة الشمسية هنا: {:,.0f} ك.و.س لكل ك.و ذروة سنويًا",
        sec_inv="الاستثمار", pv_capex="تكلفة الطاقة الشمسية (جنيه لكل ك.و ذروة)",
        batt_capex="تكلفة البطارية (جنيه لكل ك.و.س)", life="فترة التحليل (سنوات)",
        sec_co2="الانبعاثات", ef="معامل انبعاثات الشبكة (كجم CO₂ لكل ك.و.س)",
        k_payback="فترة الاسترداد البسيطة", k_annual="التوفير السنوي", k_co2="الانبعاثات المتجنَّبة سنويًا",
        k_roi="العائد خلال {} سنة", years="{:.1f} سنة", never="أكثر من {} سنة",
        co2_delta="{:.1f}% من انبعاثات الشبكة فقط", inv_head="الاستثمار والاسترداد",
        co2_head="الانبعاثات الكربونية",
        pay_cols=["المكوّن", "الاستثمار (جنيه)", "التوفير السنوي (جنيه)", "فترة الاسترداد البسيطة"],
        comp_solar="الطاقة الشمسية", comp_batt="البطارية", comp_total="الطاقة الشمسية والبطارية",
        cash_title="صافي التدفق النقدي التراكمي", x_years="السنوات", y_cum="صافي النقد التراكمي (جنيه)",
        co2_title="انبعاثات ثاني أكسيد الكربون السنوية", y_tonnes="طن CO₂ سنويًا",
        co2_cases=["الشبكة فقط", "شمسية بدون بطارية", "شمسية وبطارية"],
        co2_line="الطاقة الشمسية والبطارية تتجنبان **{t:,.0f} طن** من ثاني أكسيد الكربون سنويًا ({p:.1f}% من انبعاثات الشبكة فقط).",
        inv_note="الأرقام السنوية هي متوسط ثلاثة أيام نموذجية (صيف وربيع وخريف وشتاء)، كل يوم يمثل ثلث السنة. "
                 "فترة الاسترداد البسيطة لا تشمل التمويل أو زيادات التعريفة أو الصيانة أو استبدال البطارية.",
        batt_never="مع التعريفة الحالية لا تسترد البطارية تكلفتها خلال فترة التحليل. جرّب سيناريو التسعير حسب "
                   "وقت الاستخدام أو حدًا أضعف للشبكة أو محطة شمسية أكبر.",
        na="النتائج السنوية غير متاحة بهذه الإعدادات.",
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
        tabs=["الجدول", "الاستثمار وCO₂", "سيناريوهات", "البيانات بالساعة", "المصادر والافتراضات"],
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

**الطاقة الشمسية والموقع.** الإنتاج السنوي بالك.و.س لكل ك.و ذروة في السنة. قيمة منطقة القاهرة 1,750 تقع داخل النطاق 1,600–1,850 المنشور لمحطات الأسطح حول القاهرة الكبرى، وتُستخدم للعاشر من رمضان و6 أكتوبر. الإسكندرية (1,715) وأسوان (1,945) مضبوطتان بنسب مبنية على بيانات NASA POWER (حوالي −2% و+11% مقارنة بالقاهرة). مدينة السادات والمحلة والعين السخنة وأسيوط قيم تقديرية بالاستيفاء. الأيام الموسمية تطبق معاملات 1.25 (صيف) و1.05 (ربيع وخريف) و0.70 (شتاء) على متوسط الإنتاج اليومي. تحقق من القيم الدقيقة لموقعك عبر PVGIS.

**الاستثمار.** تكلفة الطاقة الشمسية الافتراضية 25,000 جنيه لكل ك.و ذروة، وهي منتصف النطاق 20,000–30,000 جنيه لكل ك.و المنشور في 2026 لمحطات الأسطح الصناعية من 500 ك.و فأكثر. تكلفة البطارية الافتراضية 10,000 جنيه لكل ك.و.س (حوالي 185 دولارًا) قرب الحد الأدنى من 180–300 دولار لكل ك.و.س للأنظمة التجارية المركّبة. كلاهما يتأثر بسعر الصرف، فاستبدلهما بعرض سعر حقيقي.

**الانبعاثات.** معامل الشبكة 0.559 كجم CO₂e لكل ك.و.س، متوسط الشبكة المصرية في 2025 حسب Ember. قيمة وطنية مبنية على UNFCCC لعام 2023 هي 0.533. الديزل 2.689 كجم CO₂ للتر، أي حوالي 0.75 كجم لكل ك.و.س عند 0.28 لتر لكل ك.و.س.

**الاسترداد.** فترة الاسترداد البسيطة هي الاستثمار مقسومًا على التوفير السنوي مقارنة بشراء كل الطاقة من الشبكة.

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
                tou=False, peak_start=18, peak_mult=1.4,
                city="ramadan", pv_capex=25000, batt_capex=10000, life=20, ef=0.559)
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

    st.subheader(L["sec_loc"])
    city = st.selectbox(L["city"], list(CITIES), key="city",
                        format_func=lambda k: L["city_names"][k])
    st.caption(L["yield_cap"].format(CITIES[city]))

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

    st.subheader(L["sec_inv"])
    pv_capex = st.slider(L["pv_capex"], 10000, 40000, step=500, key="pv_capex")
    batt_capex = st.slider(L["batt_capex"], 3000, 25000, step=500, key="batt_capex")
    life = st.slider(L["life"], 5, 30, key="life")

    st.subheader(L["sec_co2"])
    ef = st.slider(L["ef"], 0.30, 0.70, step=0.001, key="ef", format="%.3f")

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
ay = CITIES[city]
solar = solar_profile(season, pv, ay)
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
# Annual economics and emissions (average of three representative days)
# ----------------------------------------------------------------------------
def annual(pv_kwp, battery):
    tot = dict(cost=0.0, grid=0.0, diesel=0.0)
    for sname in SEASONS:
        r = run(solar=solar_profile(sname, pv_kwp, ay), battery=battery)
        if r is None:
            return None
        tot["cost"] += r["cost"]; tot["grid"] += r["g"].sum(); tot["diesel"] += r["d"].sum()
    k = 365 / len(SEASONS)
    return {key: v * k for key, v in tot.items()}


def tonnes(a):
    return (a["grid"] * ef + a["diesel"] * sfc * DIESEL_EF) / 1000


def pay_text(inv, sav):
    if inv <= 0:
        return "–"
    if sav <= 0 or inv / sav > life:
        return L["never"].format(life)
    return L["years"].format(inv / sav)


a_grid, a_solar, a_both = annual(0, False), annual(pv, False), annual(pv, True)
annual_ok = None not in (a_grid, a_solar, a_both) and a_grid["cost"] > 0
if annual_ok:
    inv_pv = pv * pv_capex
    inv_batt = cap * batt_capex
    inv_tot = inv_pv + inv_batt
    sav_solar = a_grid["cost"] - a_solar["cost"]
    sav_batt = a_solar["cost"] - a_both["cost"]
    sav_tot = a_grid["cost"] - a_both["cost"]
    t_grid, t_solar, t_both = tonnes(a_grid), tonnes(a_solar), tonnes(a_both)
    avoided = t_grid - t_both
    roi = (sav_tot * life - inv_tot) / inv_tot * 100 if inv_tot > 0 else 0.0
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(L["k_payback"], pay_text(inv_tot, sav_tot))
    m2.metric(L["k_annual"], money(sav_tot))
    m3.metric(L["k_co2"], f"{avoided:,.0f} t",
              delta=L["co2_delta"].format(100 * avoided / t_grid) if t_grid > 0 else None,
              delta_color="off")
    m4.metric(L["k_roi"].format(life), f"{roi:+,.0f}%")

# ----------------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------------
tab_plan, tab_inv, tab_sens, tab_data, tab_src = st.tabs(L["tabs"])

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


with tab_inv:
    if not annual_ok:
        st.info(L["na"])
    else:
        st.subheader(L["inv_head"])
        rows = [
            [L["comp_solar"], f"{inv_pv:,.0f}", f"{sav_solar:,.0f}", pay_text(inv_pv, sav_solar)],
            [L["comp_batt"], f"{inv_batt:,.0f}", f"{sav_batt:,.0f}", pay_text(inv_batt, sav_batt)],
            [L["comp_total"], f"{inv_tot:,.0f}", f"{sav_tot:,.0f}", pay_text(inv_tot, sav_tot)],
        ]
        st.dataframe(pd.DataFrame(rows, columns=L["pay_cols"]), hide_index=True)
        if cap > 0 and (sav_batt <= 0 or inv_batt / sav_batt > life):
            st.info(L["batt_never"])
        yrs = list(range(0, life + 1))
        fc = go.Figure()
        fc.add_scatter(x=yrs, y=[-inv_tot + sav_tot * y for y in yrs], mode="lines",
                       name=L["comp_total"], line=dict(color=C_BATT, width=3))
        fc.add_scatter(x=yrs, y=[-inv_pv + sav_solar * y for y in yrs], mode="lines",
                       name=L["comp_solar"], line=dict(color=C_SOLAR, width=3))
        fc.add_hline(y=0, line_color="black", line_width=1)
        fc.update_layout(height=340, title=L["cash_title"], xaxis_title=L["x_years"],
                         yaxis_title=L["y_cum"], margin=dict(t=40, b=10, l=10, r=10),
                         legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(fc, width="stretch")

        st.subheader(L["co2_head"])
        st.markdown(L["co2_line"].format(t=avoided, p=100 * avoided / t_grid if t_grid > 0 else 0))
        fe = go.Figure(go.Bar(x=L["co2_cases"], y=[t_grid, t_solar, t_both],
                              marker_color=[C_GRID, C_SOLAR, C_BATT]))
        fe.update_layout(height=320, title=L["co2_title"], yaxis_title=L["y_tonnes"],
                         margin=dict(t=40, b=10, l=10, r=10))
        st.plotly_chart(fe, width="stretch")
        st.caption(L["inv_note"])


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
            [(L["w_batt"], [cost_of(run(solar=solar_profile(season, v, ay))) for v in pvs], C_BATT),
             (L["n_batt"], [cost_of(run(solar=solar_profile(season, v, ay), battery=False))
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
