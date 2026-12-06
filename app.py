import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="CreditShadow", page_icon="📊", layout="wide")

# ================= 1. SAMPLE DATA (₹ lakh) =================
SAMPLES = {
    "ABC Manufacturing":   dict(revenue=500, operating_expenses=420, interest=12, tax=17, depreciation=15,
                                current_assets=180, current_liabilities=100, total_debt=120, equity=300, annual_debt_service=40),
    "Bright Traders":      dict(revenue=300, operating_expenses=270, interest=10, tax=5, depreciation=6,
                                current_assets=110, current_liabilities=90, total_debt=150, equity=120, annual_debt_service=25),
    "Sunrise Enterprises": dict(revenue=150, operating_expenses=142, interest=9, tax=0, depreciation=4,
                                current_assets=40, current_liabilities=55, total_debt=110, equity=40, annual_debt_service=30),
}

# ================= 2. FORMULAS =================
def emi(loan, annual_rate, years):
    r = annual_rate / 12 / 100
    n = years * 12
    return loan * r * (1 + r) ** n / ((1 + r) ** n - 1)

def label_higher_better(value, good, weak):
    if value >= good:
        return "Good"
    elif value >= weak:
        return "Watch"
    return "Weak"

def label_lower_better(value, good, weak):
    if value <= good:
        return "Good"
    elif value <= weak:
        return "Watch"
    return "Weak"

WEIGHTS = {"Current ratio": 15, "Debt to equity": 20, "Net profit margin": 15,
           "Interest coverage": 20, "DSCR with new loan": 30}
POINTS = {"Good": 1.0, "Watch": 0.5, "Weak": 0.0}

def risk_band(score):
    if score >= 75:
        return "Low risk"
    elif score >= 50:
        return "Medium risk"
    return "High risk"

OUTLOOKS = {
    "Stable":    {"growth_mean": 0.05,  "growth_sd": 0.10},
    "Slowdown":  {"growth_mean": 0.00,  "growth_sd": 0.15},
    "Recession": {"growth_mean": -0.10, "growth_sd": 0.20},
}

def monte_carlo(c, loan, rate, years, outlook, n=5000, seed=42):
    rng = np.random.default_rng(seed)
    o = OUTLOOKS[outlook]
    revenue = c["revenue"] * (1 + rng.normal(o["growth_mean"], o["growth_sd"], n))
    cost_ratio = rng.normal(c["operating_expenses"] / c["revenue"], 0.03, n)
    ebit = revenue * (1 - cost_ratio)
    pbt = ebit - c["interest"]
    net_profit = pbt - np.where(pbt > 0, 0.25 * pbt, 0)
    cash = net_profit + c["depreciation"] + c["interest"]
    sim_rate = rate + rng.normal(0, 1, n)
    r = sim_rate / 12 / 100
    m = years * 12
    sim_emi = loan * r * (1 + r) ** m / ((1 + r) ** m - 1)
    debt_service = c["annual_debt_service"] + sim_emi * 12 / 100000
    return cash, cash / debt_service

# ================= 3. SIDEBAR INPUTS =================
st.sidebar.title("CreditShadow")
st.sidebar.caption("Smarter Financial Analysis. Better Credit Decisions.")

choice = st.sidebar.selectbox("Company", list(SAMPLES) + ["Enter my own figures"])

if choice == "Enter my own figures":
    st.sidebar.markdown("**Financials (₹ lakh)**")
    base = SAMPLES["Bright Traders"]
    c = {}
    labels = {
        "revenue": "Revenue", "operating_expenses": "Operating expenses", "interest": "Interest expense",
        "tax": "Tax", "depreciation": "Depreciation", "current_assets": "Current assets",
        "current_liabilities": "Current liabilities", "total_debt": "Total debt", "equity": "Equity",
        "annual_debt_service": "Existing yearly loan repayments",
    }
    for key, label in labels.items():
        c[key] = st.sidebar.number_input(label, min_value=0.0, value=float(base[key]), step=1.0)
    name = "Your business"
else:
    c = SAMPLES[choice]
    name = choice

st.sidebar.markdown("**Proposed loan**")
loan = st.sidebar.number_input("Loan amount (₹)", min_value=100000, value=1000000, step=100000)
rate = st.sidebar.slider("Interest rate (%)", 6.0, 20.0, 11.0, 0.5)
years = st.sidebar.slider("Tenure (years)", 1, 10, 5)
outlook = st.sidebar.selectbox("Economic outlook", list(OUTLOOKS))

st.sidebar.divider()
st.sidebar.caption("Sample data is fictional. Weights, cut-offs and simulation ranges are "
                   "illustrative project assumptions, not a lending standard.")

# Guard against division by zero for typed-in figures
for key in ["revenue", "current_liabilities", "equity", "interest"]:
    if c[key] <= 0:
        st.error(f"{key.replace('_', ' ').capitalize()} must be more than 0.")
        st.stop()

# ================= 4. CALCULATIONS =================
ebit = c["revenue"] - c["operating_expenses"]
net_profit = ebit - c["interest"] - c["tax"]
cash_available = net_profit + c["depreciation"] + c["interest"]
monthly_emi = emi(loan, rate, years)
new_repayment = monthly_emi * 12 / 100000
new_dscr = cash_available / (c["annual_debt_service"] + new_repayment)

ratios = {
    "Current ratio":      (c["current_assets"] / c["current_liabilities"], label_higher_better, (1.5, 1), "{:.2f}"),
    "Debt to equity":     (c["total_debt"] / c["equity"],                  label_lower_better,  (1, 2),   "{:.2f}"),
    "Net profit margin":  (net_profit / c["revenue"] * 100,                label_higher_better, (8, 0),   "{:.1f}%"),
    "Interest coverage":  (ebit / c["interest"],                           label_higher_better, (3, 1.5), "{:.2f}x"),
    "DSCR with new loan": (new_dscr,                                       label_higher_better, (1.25, 1), "{:.2f}x"),
}
status = {k: f(v, *args) for k, (v, f, args, fmt) in ratios.items()}
score = sum(WEIGHTS[k] * POINTS[status[k]] for k in WEIGHTS)
band = risk_band(score)

cash_sims, dscr_sims = monte_carlo(c, loan, rate, years, outlook)
stress_prob = (dscr_sims < 1).mean()
worst_dscr = np.percentile(dscr_sims, 5)
expected_cash = cash_sims.mean()
worst_cash = np.percentile(cash_sims, 5)
cfar = expected_cash - worst_cash
LGD = 0.45
expected_loss = stress_prob * LGD * loan

# ================= 5. PAGE =================
st.title(name)
st.caption(f"Figures in ₹ lakh · Loan ₹{loan:,.0f} at {rate}% for {years} years · Outlook: {outlook}")

col1, col2, col3 = st.columns(3)
band_icon = {"Low risk": "🟢", "Medium risk": "🟡", "High risk": "🔴"}[band]
col1.metric("Credit score", f"{score:.0f} / 100", f"{band_icon} {band}", delta_color="off")
col2.metric("Monthly EMI", f"₹{monthly_emi:,.0f}")
col3.metric("Chance of repayment stress", f"{stress_prob * 100:.1f}%")

st.subheader("Financial health")
icon = {"Good": "🟢", "Watch": "🟡", "Weak": "🔴"}
cols = st.columns(5)
for col, (k, (v, f, args, fmt)) in zip(cols, ratios.items()):
    col.metric(k, fmt.format(v))
    col.write(f"{icon[status[k]]} {status[k]}")

st.write(f"Revenue ₹{c['revenue']:.0f}L · EBIT ₹{ebit:.0f}L · Net profit ₹{net_profit:.0f}L")

st.subheader("Stress test: 5,000 simulated next years")
left, right = st.columns([2, 1])
with left:
    fig = px.histogram(x=dscr_sims, nbins=60, labels={"x": "DSCR"})
    fig.add_vline(x=1, line_color="red", line_dash="dash", annotation_text="Can't repay below 1.0")
    fig.update_layout(height=350, margin=dict(t=30, b=10), yaxis_title="Scenarios")
    st.plotly_chart(fig, width="stretch")
with right:
    st.metric("95% worst-case DSCR", f"{worst_dscr:.2f}")
    st.metric("Cash flow at risk (95%)", f"₹{cfar:.1f}L")
    st.metric("Expected loss", f"₹{expected_loss:,.0f}")
    st.caption("Expected loss = stress probability × 45% LGD × loan amount")

with st.expander("Repayment schedule"):
    r = rate / 12 / 100
    balance = loan
    rows = []
    for month in range(1, years * 12 + 1):
        interest_part = balance * r
        principal_part = monthly_emi - interest_part
        balance -= principal_part
        rows.append({"Month": month, "EMI (₹)": round(monthly_emi), "Interest (₹)": round(interest_part),
                     "Principal (₹)": round(principal_part), "Balance (₹)": round(max(balance, 0))})
    schedule = pd.DataFrame(rows)
    st.write(f"Total interest paid: ₹{schedule['Interest (₹)'].sum():,.0f}")
    st.dataframe(schedule, hide_index=True, width="stretch")

st.caption("CreditShadow is a decision-support tool. It does not approve or reject loans.")
