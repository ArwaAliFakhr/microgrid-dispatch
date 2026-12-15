"""Microgrid Energy Dispatch: Streamlit dashboard.

The LP in solve() is the same model as your Colab notebook, with the
hard-coded globals turned into parameters so the sidebar can drive it.

Run:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import linprog

st.set_page_config(page_title="Microgrid dispatch", page_icon="⚡", layout="wide")

# ----------------------------------------------------------------------------
# Data (from Cell 1 of the notebook)
# ----------------------------------------------------------------------------
T = 24
HOURS = np.arange(T)
ETA_C, ETA_D = 0.95, 0.95

DEMAND = np.array([180, 170, 165, 165, 175, 210, 280, 360, 420, 450, 460, 465,
                   470, 465, 455, 440, 430, 470, 540, 580, 520, 420, 300, 220], float)
SOLAR = np.array([0 if (h < 6 or h > 18) else 600 * np.sin(np.pi * (h - 6) / 12) ** 1.5
                  for h in HOURS])

# Colours follow the physical sources so the charts read at a glance
C_SOLAR, C_GRID, C_DIESEL, C_BATT = "#f5b301", "#4a7bd0", "#7a7a7a", "#3aa36b"


def make_price(off_peak, shoulder, peak):
    """Off-peak 00-05 and 22-23, evening peak 17-20, shoulder otherwise."""
    p = np.full(T, shoulder, float)
    p[0:6] = off_peak
    p[17:21] = peak
    p[22:24] = off_peak
    return p


# ----------------------------------------------------------------------------
# LP model (Cell 2 of the notebook, parameterised)
# ----------------------------------------------------------------------------
def solve(demand, solar, price, diesel_cost, batt_wear,
          g_max, dg_max, cap, p_max, battery=True):
    soc_min, soc_0 = 0.20 * cap, 0.50 * cap
    # x = [ g | d | s | ch | dis | soc ]
    iG, iD, iS, iC, iX, iE = 0, T, 2 * T, 3 * T, 4 * T, 5 * T
    N = 5 * T + (T + 1)

    c = np.zeros(N)
    c[iG:iG + T] = price
    c[iD:iD + T] = diesel_cost
    c[iC:iC + T] = batt_wear / 2
    c[iX:iX + T] = batt_wear / 2

    A_eq, b_eq = [], []
    for t in range(T):
        r = np.zeros(N)                      # power balance
        r[iG + t] = r[iD + t] = r[iS + t] = r[iX + t] = 1
        r[iC + t] = -1
        A_eq.append(r); b_eq.append(demand[t])
        r = np.zeros(N)                      # battery dynamics
        r[iE + t + 1] = 1; r[iE + t] = -1
        r[iC + t] = -ETA_C; r[iX + t] = 1 / ETA_D
        A_eq.append(r); b_eq.append(0)
    r = np.zeros(N); r[iE] = 1               # initial SoC
    A_eq.append(r); b_eq.append(soc_0)

    r = np.zeros(N); r[iE + T] = -1          # final SoC >= initial SoC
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
# Sidebar
# ----------------------------------------------------------------------------
DEFAULTS = dict(cap=1000, p_max=250, wear=0.01, dg_max=250, diesel_cost=0.40,
                g_max=450, off=0.08, shoulder=0.14, peak=0.32,
                demand_pct=100, solar_pct=100)
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def reset_defaults():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


with st.sidebar:
    st.header("Settings")
    st.button("Reset to defaults", on_click=reset_defaults)

    st.subheader("Battery")
    cap = st.slider("Capacity (kWh)", 0, 3000, step=50, key="cap")
    p_max = st.slider("Charge / discharge power (kW)", 25, 600, step=25, key="p_max")
    with st.expander("Advanced"):
        wear = st.slider("Wear cost ($/kWh throughput)", 0.0, 0.10, step=0.005,
                         key="wear", format="%.3f")

    st.subheader("Diesel generator")
    dg_max = st.slider("Capacity (kW)", 0, 600, step=25, key="dg_max")
    diesel_cost = st.slider("Fuel cost ($/kWh)", 0.20, 0.80, step=0.01, key="diesel_cost")

    st.subheader("Utility grid")
    g_max = st.slider("Import limit (kW)", 100, 800, step=25, key="g_max")
    off = st.slider("Off-peak price ($/kWh)", 0.02, 0.30, step=0.01, key="off")
    shoulder = st.slider("Shoulder price ($/kWh)", 0.02, 0.50, step=0.01, key="shoulder")
    peak = st.slider("Evening peak price ($/kWh)", 0.05, 0.80, step=0.01, key="peak")

    st.subheader("Scenario")
    demand_pct = st.slider("Demand (% of baseline)", 50, 150, step=5, key="demand_pct")
    solar_pct = st.slider("Solar output (% of baseline)", 0, 200, step=10, key="solar_pct")

demand = DEMAND * demand_pct / 100
solar = SOLAR * solar_pct / 100
price = make_price(off, shoulder, peak)

P = dict(demand=demand, solar=solar, price=price, diesel_cost=diesel_cost,
         batt_wear=wear, g_max=g_max, dg_max=dg_max, cap=cap, p_max=p_max)


def run(**override):
    return solve(**{**P, **override})


# ----------------------------------------------------------------------------
# Solve
# ----------------------------------------------------------------------------
st.title("Microgrid energy dispatch")
st.caption("The cheapest 24-hour plan for meeting a facility's demand with solar, "
           "a battery, the utility grid and a backup diesel generator. "
           "Change a setting on the left and the plan re-solves instantly.")

best = run()
nobat = run(battery=False)

if best is None:
    st.error("No feasible schedule: the grid limit and generator capacity can't cover "
             "demand in some hours. Raise the grid import limit or diesel capacity, "
             "or lower demand.")
    st.stop()


def hour_ranges(mask):
    """[False, True, True, ...] -> '01:00–03:00, 10:00–14:00'"""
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


# ----------------------------------------------------------------------------
# KPIs
# ----------------------------------------------------------------------------
k1, k2, k3, k4 = st.columns(4)
if nobat is not None:
    sav = nobat["cost"] - best["cost"]
    k1.metric("Daily cost", f"${best['cost']:,.2f}",
              delta=f"-${sav:,.2f} vs no battery" if sav >= 0.005 else "same as no battery",
              delta_color="inverse" if sav >= 0.005 else "off")
else:
    k1.metric("Daily cost", f"${best['cost']:,.2f}", delta="no-battery case infeasible",
              delta_color="off")
k2.metric("Grid", f"${price @ best['g']:,.2f}", delta=f"{best['g'].sum():,.0f} kWh",
          delta_color="off")
k3.metric("Diesel", f"${diesel_cost * best['d'].sum():,.2f}",
          delta=f"{best['d'].sum():,.0f} kWh", delta_color="off")
k4.metric("Solar used", f"{best['s'].sum():,.0f} kWh",
          delta=f"of {solar.sum():,.0f} kWh available", delta_color="off")

charging = hour_ranges(best["ch"] > 1)
discharging = hour_ranges(best["dis"] > 1)
if charging and discharging:
    st.markdown(f"The battery charges during **{charging}** and discharges during "
                f"**{discharging}**.")
else:
    st.markdown("The battery isn't used in this scenario.")

# ----------------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------------
tab_plan, tab_sens, tab_data = st.tabs(["Schedule", "What-if sweeps", "Hourly data"])

with tab_plan:
    x = [f"{h:02d}:00" for h in HOURS]
    fig = go.Figure()
    fig.add_bar(x=x, y=best["s"], name="Solar", marker_color=C_SOLAR)
    fig.add_bar(x=x, y=best["g"], name="Grid", marker_color=C_GRID)
    fig.add_bar(x=x, y=best["d"], name="Diesel", marker_color=C_DIESEL)
    fig.add_bar(x=x, y=best["dis"], name="Battery discharge", marker_color=C_BATT)
    fig.add_scatter(x=x, y=demand + best["ch"], name="Demand + battery charging",
                    mode="lines", line=dict(color="black", dash="dash", width=2))
    fig.update_layout(barmode="stack", height=420, margin=dict(t=40, b=10, l=10, r=10),
                      title="Where each hour's energy comes from",
                      yaxis_title="kWh per hour",
                      legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(fig, width="stretch")

    left, right = st.columns(2)
    with left:
        f2 = go.Figure()
        f2.add_scatter(x=list(range(T + 1)), y=best["soc"], mode="lines+markers",
                       name="State of charge", line=dict(color=C_BATT, width=3))
        f2.add_hline(y=0.2 * cap, line_dash="dot", line_color="#c0392b",
                     annotation_text="Minimum (20%)", annotation_position="bottom right")
        f2.add_hline(y=cap, line_dash="dot", line_color="#c0392b",
                     annotation_text="Capacity", annotation_position="top right")
        f2.update_layout(height=320, margin=dict(t=40, b=10, l=10, r=10),
                         title="Battery state of charge", yaxis_title="kWh",
                         xaxis_title="Hour of day", showlegend=False)
        st.plotly_chart(f2, width="stretch")
    with right:
        f3 = go.Figure()
        f3.add_scatter(x=list(HOURS), y=price, mode="lines", line_shape="hv",
                       name="Grid tariff", line=dict(color=C_GRID, width=3))
        f3.add_hline(y=diesel_cost, line_dash="dash", line_color=C_DIESEL,
                     annotation_text="Diesel cost", annotation_position="top left")
        f3.update_layout(height=320, margin=dict(t=40, b=10, l=10, r=10),
                         title="Grid tariff vs diesel cost", yaxis_title="$/kWh",
                         xaxis_title="Hour of day", showlegend=False)
        st.plotly_chart(f3, width="stretch")


def sweep_chart(title, xs, series, xtitle):
    fig = go.Figure()
    for name, ys, color in series:
        fig.add_scatter(x=xs, y=[np.nan if v is None else v for v in ys],
                        mode="lines+markers", name=name, line=dict(color=color, width=3))
    fig.update_layout(height=320, title=title, xaxis_title=xtitle,
                      yaxis_title="Daily cost ($)", margin=dict(t=40, b=10, l=10, r=10),
                      legend=dict(orientation="h", y=-0.3))
    return fig


def cost_of(r):
    return None if r is None else r["cost"]


with tab_sens:
    st.caption("Each chart changes one setting and keeps the rest as set in the sidebar. "
               "Gaps mean no feasible schedule exists.")
    caps = [0, 250, 500, 750, 1000, 1500, 2000, 3000]
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(sweep_chart(
            "Battery capacity", caps,
            [("With battery", [cost_of(run(cap=c)) for c in caps], C_BATT)],
            "Battery capacity (kWh)"), width="stretch")
    with c2:
        gl = list(range(250, 651, 50))
        st.plotly_chart(sweep_chart(
            "Grid import limit", gl,
            [("With battery", [cost_of(run(g_max=g)) for g in gl], C_BATT),
             ("No battery", [cost_of(run(g_max=g, battery=False)) for g in gl], C_DIESEL)],
            "Grid import limit (kW)"), width="stretch")
    pk = [round(v, 2) for v in np.arange(0.10, 0.61, 0.05)]
    st.plotly_chart(sweep_chart(
        "Evening peak tariff", pk,
        [("With battery", [cost_of(run(price=make_price(off, shoulder, v))) for v in pk], C_BATT),
         ("No battery", [cost_of(run(price=make_price(off, shoulder, v), battery=False))
                         for v in pk], C_DIESEL)],
        "Peak price ($/kWh)"), width="stretch")

with tab_data:
    df = pd.DataFrame({
        "Hour": [f"{h:02d}:00" for h in HOURS],
        "Demand (kWh)": demand,
        "Solar available (kWh)": solar,
        "Solar used (kWh)": best["s"],
        "Grid (kWh)": best["g"],
        "Diesel (kWh)": best["d"],
        "Battery charge (kWh)": best["ch"],
        "Battery discharge (kWh)": best["dis"],
        "Battery level at end of hour (kWh)": best["soc"][1:],
        "Grid price ($/kWh)": price,
    }).round(2)
    st.dataframe(df, hide_index=True)
    st.download_button("Download schedule as CSV", df.to_csv(index=False),
                       file_name="dispatch_schedule.csv", mime="text/csv")
