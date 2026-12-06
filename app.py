import io

import numpy as np
import requests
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


# ================= 2b. LOAN RECOMMENDATION ENGINE =================
COST_OF_FUNDS = 8.0           # bank's own borrowing cost, % (illustrative)
OPERATING_COST = 2.0          # % (illustrative)
PROFIT_MARGIN = 1.5           # % (illustrative)

def stress_probability(c, loan, rate, years, outlook):
    _, d = monte_carlo(c, loan, rate, years, outlook, n=2000)
    return (d < 1).mean()

def max_safe_loan(c, rate, years, outlook, target, upper=50000000):
    """Largest loan whose stress probability stays at or below the target (binary search)."""
    if stress_probability(c, 1, rate, years, outlook) > target:
        return 0
    low, high = 0, upper
    for _ in range(30):
        mid = (low + high) / 2
        if stress_probability(c, mid, rate, years, outlook) <= target:
            low = mid
        else:
            high = mid
    return int(low // 10000 * 10000)

def risk_based_rate(pd_proxy, lgd):
    """Cost of funds + operating cost + expected loss rate + profit margin."""
    return COST_OF_FUNDS + OPERATING_COST + pd_proxy * lgd * 100 + PROFIT_MARGIN

# ================= 2c. AI ANALYST =================
def get_secret(name):
    try:
        return st.secrets[name]
    except Exception:
        return None

@st.cache_data(ttl=3600, show_spinner=False)
def pick_gemini_model(api_key):
    preferred = get_secret("GEMINI_MODEL")
    if preferred:
        return preferred
    r = requests.get("https://generativelanguage.googleapis.com/v1beta/models",
                     params={"key": api_key, "pageSize": 200}, timeout=20)
    r.raise_for_status()
    names = [m["name"].split("/")[-1] for m in r.json().get("models", [])
             if "generateContent" in m.get("supportedGenerationMethods", [])]
    flash = [n for n in names if "flash" in n and "lite" not in n and "preview" not in n
             and "exp" not in n and "image" not in n and "tts" not in n and "live" not in n]
    return sorted(flash)[-1] if flash else names[0]

@st.cache_data(ttl=3600, show_spinner=False)
def ai_explanation(api_key, facts):
    model = pick_gemini_model(api_key)
    prompt = (
        "You are a credit analyst at an Indian bank. Using ONLY the figures below, write a short "
        "credit assessment in plain English for an MSME loan (about 150 words): 1) overall verdict, "
        "2) main strengths, 3) main risks, 4) one practical suggestion. Do not invent any numbers. "
        "Amounts are in Indian rupees; 'L' means lakh. End by noting this is decision support only.\n\n"
        + facts
    )
    r = requests.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        params={"key": api_key},
        json={"contents": [{"parts": [{"text": prompt}]}]},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()["candidates"][0]["content"]["parts"][0]["text"], model

def rule_based_explanation(name, score, band, status, stress_prob, safe_loan, loan, target):
    good = [k for k, v in status.items() if v == "Good"]
    weak = [k for k, v in status.items() if v == "Weak"]
    text = f"{name} scores {score:.0f}/100 ({band.lower()}). "
    if good:
        text += "Strengths: " + ", ".join(good).lower() + ". "
    if weak:
        text += "Weak areas: " + ", ".join(weak).lower() + ". "
    text += f"In {stress_prob*100:.0f}% of simulated next years the business could not cover its repayments. "
    if safe_loan == 0:
        text += f"Even without the new loan, risk is above the {target*100:.0f}% limit, so no new loan is advisable."
    elif loan > safe_loan:
        text += f"The requested loan is above the recommended maximum of ₹{safe_loan:,.0f}."
    else:
        text += f"The requested loan is within the recommended maximum of ₹{safe_loan:,.0f}."
    return text

# ================= 2d. PDF REPORT =================
def build_pdf(name, inputs, ratio_rows, summary_rows, explanation, chart_png):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, topMargin=40, bottomMargin=40)
    styles = getSampleStyleSheet()
    rs = "Rs. "
    def clean(t):
        return str(t).replace("₹", rs).replace("🟢 ", "").replace("🟡 ", "").replace("🔴 ", "")

    def table(rows, widths):
        t = Table([[clean(x) for x in r] for r in rows], colWidths=widths)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E6F1FB")),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]))
        return t

    story = [
        Paragraph("CreditShadow – MSME Credit Assessment Report", styles["Title"]),
        Paragraph(clean(f"{name} · {inputs}"), styles["Normal"]),
        Spacer(1, 12),
        Paragraph("Summary", styles["Heading2"]),
        table([["Measure", "Result"]] + summary_rows, [220, 250]),
        Spacer(1, 12),
        Paragraph("Financial ratios", styles["Heading2"]),
        table([["Ratio", "Value", "Status"]] + ratio_rows, [200, 130, 140]),
        Spacer(1, 12),
        Paragraph("Analyst comment", styles["Heading2"]),
        Paragraph(clean(explanation).replace("\n", "<br/>"), styles["Normal"]),
    ]
    if chart_png:
        story += [Spacer(1, 12), Paragraph("Stress test", styles["Heading2"]),
                  Image(io.BytesIO(chart_png), width=440, height=220)]
    story += [Spacer(1, 16), Paragraph(
        "Figures are based on the inputs provided. Weights, cut-offs and simulation ranges are "
        "illustrative project assumptions. CreditShadow is a decision-support tool and does not "
        "approve or reject loans.", styles["Italic"])]
    doc.build(story)
    return buf.getvalue()

# ================= 3. SIDEBAR INPUTS =================
st.sidebar.title("CreditShadow")
st.sidebar.caption("Smarter Financial Analysis. Better Credit Decisions.")

choice = st.sidebar.selectbox("Company", list(SAMPLES) + ["Enter my own figures"])

if choice == "Enter my own figures":
    name = st.sidebar.text_input("Business name", value="", placeholder="Kunal Textiles Pvt Ltd").strip() or "Your business"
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
else:
    c = SAMPLES[choice]
    name = choice

st.sidebar.markdown("**Proposed loan**")
loan = st.sidebar.number_input("Loan amount (₹)", min_value=100000, value=1000000, step=100000)
rate = st.sidebar.slider("Interest rate (%)", 6.0, 20.0, 11.0, 0.5)
years = st.sidebar.slider("Tenure (years)", 1, 10, 5)
outlook = st.sidebar.selectbox("Economic outlook", list(OUTLOOKS))
target_stress = st.sidebar.slider("Lender risk appetite: max acceptable stress (%)", 5, 40, 20, 5) / 100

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
col1.metric("Credit score", f"{score:.0f} / 100")
col1.write(f"{band_icon} {band}")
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


# ---------- Loan recommendation ----------
st.subheader("Loan recommendation")
safe_loan = max_safe_loan(c, rate, years, outlook, target_stress)
priced_rate = risk_based_rate(stress_prob, LGD)
r1, r2, r3 = st.columns(3)
r1.metric("Maximum safe loan", f"₹{safe_loan:,.0f}")
r2.metric("Risk-based interest rate", f"{priced_rate:.1f}%" if stress_prob <= 0.30 else "Not priceable")
if safe_loan == 0:
    verdict = "🔴 No new loan advisable"
elif loan <= safe_loan:
    verdict = "🟢 Requested loan is within the safe limit"
else:
    verdict = "🟡 Reduce the loan or add security"
r3.write("**Indication**")
r3.write(verdict)
st.caption(f"Maximum safe loan = largest amount that keeps the chance of repayment stress at or below "
           f"{target_stress*100:.0f}% (found by re-running the Monte Carlo). Risk-based rate = cost of funds "
           f"{COST_OF_FUNDS}% + operating cost {OPERATING_COST}% + expected loss rate + margin {PROFIT_MARGIN}%. "
           f"All are illustrative assumptions.")

# ---------- AI analyst ----------
st.subheader("AI analyst")
facts = "\n".join([
    f"Business: {name}",
    f"Revenue {c['revenue']:.0f}L, EBIT {ebit:.0f}L, net profit {net_profit:.0f}L",
    *[f"{k}: {fmt.format(v)} ({status[k]})" for k, (v, f, args, fmt) in ratios.items()],
    f"Credit score: {score:.0f}/100 ({band})",
    f"Requested loan: Rs {loan:,.0f} at {rate}% for {years} years, EMI Rs {monthly_emi:,.0f}/month",
    f"Economic outlook: {outlook}",
    f"Chance of repayment stress (Monte Carlo, 5,000 runs): {stress_prob*100:.1f}%",
    f"95% worst-case DSCR: {worst_dscr:.2f}; cash flow at risk: {cfar:.1f}L; expected loss: Rs {expected_loss:,.0f}",
    f"Maximum safe loan (stress at or below {target_stress*100:.0f}%): Rs {safe_loan:,.0f}",
])
explanation = rule_based_explanation(name, score, band, status, stress_prob, safe_loan, loan, target_stress)
api_key = get_secret("GEMINI_API_KEY")
if api_key:
    if st.button("Generate AI assessment"):
        st.session_state["ai_for"] = facts
    if st.session_state.get("ai_for") == facts:
        try:
            with st.spinner("The AI analyst is reading the numbers..."):
                explanation, model_used = ai_explanation(api_key, facts)
            st.info(explanation)
            st.caption(f"Written by {model_used} from the calculated figures above. AI can make mistakes.")
        except Exception as e:
            st.warning(f"AI is unavailable right now ({type(e).__name__}). Showing the standard summary.")
            st.info(explanation)
    else:
        st.info(explanation)
        st.caption("Standard summary. Click the button for a detailed AI assessment.")
else:
    st.info(explanation)
    st.caption("Standard summary. Add a GEMINI_API_KEY in the app's secrets to enable the AI analyst.")

# ---------- PDF report ----------
ratio_rows = [[k, fmt.format(v), status[k]] for k, (v, f, args, fmt) in ratios.items()]
summary_rows = [
    ["Credit score", f"{score:.0f} / 100 ({band})"],
    ["Monthly EMI", f"₹{monthly_emi:,.0f}"],
    ["Chance of repayment stress", f"{stress_prob*100:.1f}%"],
    ["95% worst-case DSCR", f"{worst_dscr:.2f}"],
    ["Cash flow at risk (95%)", f"₹{cfar:.1f}L"],
    ["Expected loss", f"₹{expected_loss:,.0f}"],
    ["Maximum safe loan", f"₹{safe_loan:,.0f}"],
    ["Indication", verdict],
]
def chart_for_pdf(dscr_sims):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figm, ax = plt.subplots(figsize=(8, 4), dpi=110)
    ax.hist(dscr_sims, bins=60, color="#378ADD")
    ax.axvline(1, color="red", linestyle="--", label="Can't repay below 1.0")
    ax.set_xlabel("DSCR"); ax.set_ylabel("Scenarios"); ax.legend()
    ax.set_title("DSCR across 5,000 simulated next years")
    out = io.BytesIO(); figm.tight_layout(); figm.savefig(out, format="png"); plt.close(figm)
    return out.getvalue()

try:
    chart_png = chart_for_pdf(dscr_sims)
except Exception:
    chart_png = None
pdf = build_pdf(name, f"Loan ₹{loan:,.0f} at {rate}% for {years} years · Outlook: {outlook}",
                ratio_rows, summary_rows, explanation, chart_png)
st.download_button("Download PDF report", pdf, file_name="CreditShadow_" + "".join(ch if ch.isalnum() else "_" for ch in name) + ".pdf",
                   mime="application/pdf")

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
