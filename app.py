"""CreditShadow – AI-Powered MSME Credit Risk Assessment and Loan Decision Support System.

Screens only. The finance is in engine.py and the PDF report in report.py.
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

import engine as E
from engine import inr

st.set_page_config(page_title="CreditShadow", page_icon="📊", layout="wide")

# ============================== STYLE ==============================
st.markdown("""
<style>
.block-container {padding-top: 3.2rem; padding-bottom: 3rem;}
.hero {background: #0C2D57; color: #fff; border-radius: 14px; padding: 18px 24px; margin-bottom: 14px;
       display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;}
.hero h1 {color: #fff; font-size: 1.7rem; margin: 0; padding: 0;}
.hero p {color: #C9D6E8; margin: 2px 0 0; font-size: 0.92rem;}
.chip {background: rgba(255,255,255,0.12); border: 1px solid rgba(255,255,255,0.25); color: #fff;
       border-radius: 999px; padding: 4px 12px; font-size: 0.82rem; white-space: nowrap;}
.verdict {border-radius: 12px; padding: 14px 18px; margin: 4px 0 16px; font-size: 1.05rem;}
.verdict b {font-size: 1.15rem;}
.v-green {background: #EAF3DE; color: #27500A; border: 1px solid #97C459;}
.v-amber {background: #FAEEDA; color: #633806; border: 1px solid #EF9F27;}
.v-red {background: #FCEBEB; color: #791F1F; border: 1px solid #F09595;}
.badge {display: inline-block; border-radius: 6px; padding: 2px 9px; font-size: 0.8rem; font-weight: 600;}
.b-Good {background: #EAF3DE; color: #27500A;}
.b-Watch {background: #FAEEDA; color: #633806;}
.b-Weak {background: #FCEBEB; color: #791F1F;}
.ratio-name {color: #5F5E5A; font-size: 0.85rem; margin-bottom: 2px;}
.ratio-val {font-size: 1.6rem; font-weight: 600; color: #1F2933; margin-bottom: 4px;}
.ratio-note {color: #5F5E5A; font-size: 0.8rem; margin: 8px 0 6px; line-height: 1.35;}
.interp {margin: 0 0 10px; line-height: 1.5;}
.formula {color: #5F5E5A; font-size: 0.85rem;}
.note {color: #5F5E5A; font-size: 0.85rem;}
div[data-testid="stMetric"] {background: #F4F7FB; border-radius: 12px; padding: 12px 16px;}
.stTabs [data-baseweb="tab-list"] {gap: 4px;}
.stTabs [data-baseweb="tab"] {padding: 8px 14px; border-radius: 8px 8px 0 0;}
</style>
""", unsafe_allow_html=True)

# ============================== SIDEBAR ==============================
st.sidebar.markdown("## CreditShadow")
st.sidebar.caption("Smarter Financial Analysis. Better Credit Decisions.")

st.sidebar.markdown("#### 1 · Borrower")
choice = st.sidebar.selectbox("Company", list(E.SAMPLES) + ["Enter my own figures"])
if choice == "Enter my own figures":
    name = st.sidebar.text_input("Business name", placeholder="Kunal Textiles Pvt Ltd").strip() or "Your business"
    with st.sidebar.expander("Financials (₹ lakh)", expanded=True):
        base = E.SAMPLES["Bright Traders"]
        c = {k: st.number_input(lbl, min_value=0.0, value=float(base[k]), step=1.0)
             for k, lbl in E.FIELD_LABELS.items()}
else:
    name, c = choice, E.SAMPLES[choice]

st.sidebar.markdown("#### 2 · Loan request")
loan = st.sidebar.number_input("Loan amount (₹)", min_value=100000, value=1000000, step=100000)
years = st.sidebar.slider("Tenure (years)", 1, 10, 5)
floating = st.sidebar.radio("Interest type", ["Floating (linked to RBI repo)", "Fixed"], horizontal=False) \
    .startswith("Floating")

st.sidebar.markdown("#### 3 · RBI and economy")
repo = st.sidebar.number_input("RBI repo rate (%)", min_value=2.0, max_value=12.0, value=E.CURRENT_REPO, step=0.25,
                               help=f"Policy repo rate after the RBI MPC meeting of {E.REPO_AS_OF}.")
spread = st.sidebar.slider("Bank spread over repo (%)", 2.0, 10.0, 5.0, 0.25)
stance = st.sidebar.selectbox("Expected RBI policy (next 12 months)", list(E.RBI_STANCES))
outlook = st.sidebar.selectbox("Business outlook", list(E.OUTLOOKS))

st.sidebar.markdown("#### 4 · Lender settings")
target = st.sidebar.slider("Risk appetite: max acceptable stress (%)", 5, 40, 20, 5) / 100

st.sidebar.divider()
st.sidebar.caption("Sample data is fictional. Weights, cut-offs, simulation ranges and pricing inputs are "
                   "illustrative project assumptions, not a lending standard.")

for key in ["revenue", "current_liabilities", "equity", "interest", "total_assets"]:
    if c[key] <= 0:
        st.error(f"{E.FIELD_LABELS[key]} must be more than 0.")
        st.stop()
if c["total_assets"] <= c["equity"]:
    st.error("Total assets must be larger than equity (assets = equity + liabilities).")
    st.stop()

# ============================== CALCULATIONS ==============================
rate = repo + spread
a = E.analyse(c, loan, rate, years)
cash, dscr, repo_moves = E.monte_carlo(c, loan, repo, spread, years, outlook, stance, floating)
m = E.risk_metrics(cash, dscr)
expected_loss = m["stress"] * E.LGD * loan
shocks = E.rate_shock_table(c, loan, repo, spread, years, outlook, stance, floating)
safe_loan = E.max_safe_loan(c, repo, spread, years, outlook, stance, floating, target)
priced_rate, priced_amount = E.pricing(c, loan, safe_loan, repo, spread, years, outlook, stance, floating)
v_colour, v_text = E.verdict(safe_loan, loan)
ml = E.ml_predict(c, a)
summary = E.standard_summary(name, a, m, safe_loan, loan, target, repo, stance, ml)
ICON = {"Good": "🟢", "Watch": "🟡", "Weak": "🔴"}

# ============================== AI ANALYST ==============================
def get_secret(key):
    try:
        return st.secrets[key]
    except Exception:
        return None


GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta"
FALLBACK_MODELS = ["gemini-flash-lite-latest", "gemini-flash-latest", "gemini-2.5-flash-lite"]


def gemini_headers(api_key):
    # New AI Studio keys (starting "AQ.") must be sent in this header
    return {"x-goog-api-key": api_key, "Content-Type": "application/json"}


@st.cache_data(ttl=3600, show_spinner=False)
def candidate_models(api_key):
    preferred = get_secret("GEMINI_MODEL")
    if preferred:
        return [preferred]
    try:
        r = requests.get(f"{GEMINI_URL}/models", headers=gemini_headers(api_key),
                         params={"pageSize": 200}, timeout=20)
        r.raise_for_status()
        names = [x["name"].split("/")[-1] for x in r.json().get("models", [])
                 if "generateContent" in x.get("supportedGenerationMethods", [])]
        ok = [n for n in names if "flash" in n and not any(w in n for w in
              ["preview", "exp", "image", "tts", "live", "audio", "thinking"])]
        lite = sorted([n for n in ok if "lite" in n], reverse=True)[:2]   # fastest first
        flash = sorted([n for n in ok if "lite" not in n], reverse=True)[:1]
        return lite + flash + FALLBACK_MODELS
    except Exception:
        return FALLBACK_MODELS


def gemini_error(r):
    try:
        msg = r.json().get("error", {}).get("message", "")
    except Exception:
        msg = r.text[:200]
    return f"HTTP {r.status_code}: {msg}"


@st.cache_data(ttl=3600, show_spinner=False)
def ai_explanation(api_key, facts):
    prompt = ("You are a senior credit analyst at an Indian bank preparing a note for a credit committee. Using ONLY "
              "the figures below, write at most 130 words in exactly four short paragraphs (one or two sentences each) that start with these labels "
              "in bold: **Verdict:**, **Strengths:**, **Risks:** (include the effect of RBI interest rates), "
              "**Suggestion:**. Use advisory language such as 'recommended' or 'suitable for consideration'; never say "
              "'approve' or 'reject', because the credit committee makes the decision. Do not invent numbers. Amounts "
              "are in Indian rupees; 'L' means lakh. No tables or headings.\n\n" + facts)
    last_error = "no model available"
    body = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"maxOutputTokens": 800}}
    for model in list(dict.fromkeys(candidate_models(api_key)))[:4]:
        try:
            r = requests.post(f"{GEMINI_URL}/models/{model}:generateContent", headers=gemini_headers(api_key),
                              json=body, timeout=40)
        except requests.exceptions.Timeout:
            last_error = f"{model} took too long to answer"
            continue
        if r.status_code == 200:
            parts = r.json()["candidates"][0]["content"].get("parts", [])
            text = "".join(p.get("text", "") for p in parts).strip()
            if text:
                return text, model
            last_error = f"{model} returned an empty answer"
            continue
        last_error = gemini_error(r)
        if r.status_code in (401, 403):  # key problem: other models will fail the same way
            break
    raise RuntimeError(last_error)


facts = "\n".join([
    f"Business: {name}",
    f"Revenue {c['revenue']:.0f}L, EBIT {a['ebit']:.0f}L, net profit {a['net_profit']:.0f}L",
    *[f"{k}: {E.FORMATS[k].format(v)} ({a['status'][k]})" for k, v in a["values"].items()],
    f"Credit score: {a['score']:.0f}/100 ({a['band']})",
    f"AI (machine-learning) default probability within 1 year: {ml['pd'] * 100:.1f}% "
    f"(riskier than {ml['percentile']}% of 5,910 training companies; {ml['grade']} AI risk)",
    f"Loan: {inr(loan)} for {years} years at {rate:.2f}% ({'floating, repo-linked' if floating else 'fixed'}); "
    f"EMI {inr(a['monthly_emi'])}/month",
    f"RBI repo rate {repo:.2f}%; expected RBI policy: {stance}; business outlook: {outlook}",
    f"Chance of repayment stress (5,000 simulations): {m['stress'] * 100:.1f}%",
    f"If repo rises 200 bps: stress {shocks[-1]['Stress probability'] * 100:.1f}%",
    f"95% worst-case DSCR {m['worst_dscr']:.2f}; cash flow at risk {m['cfar']:.1f}L; expected loss {inr(expected_loss)}",
    f"Maximum safe loan (stress <= {target * 100:.0f}%): {inr(safe_loan)}; indication: {v_text}",
])

# ============================== HEADER ==============================
st.markdown(f"""
<div class="hero">
  <div><h1>{name}</h1>
  <p>Loan request {inr(loan)} · {years} years · {rate:.2f}% {'floating' if floating else 'fixed'}</p></div>
  <div style="display:flex; gap:8px; flex-wrap:wrap;">
    <span class="chip">RBI repo {repo:.2f}%</span>
    <span class="chip">{stance.split(' (')[0]}</span>
    <span class="chip">Outlook: {outlook}</span>
  </div>
</div>""", unsafe_allow_html=True)

st.markdown(f'<div class="verdict v-{v_colour}"><b>{v_text}</b> &nbsp;·&nbsp; Credit score {a["score"]:.0f}/100 '
            f'({a["band"].lower()}) &nbsp;·&nbsp; AI default risk {ml["pd"] * 100:.1f}% ({ml["grade"].lower()}) '
            f'&nbsp;·&nbsp; {m["stress"] * 100:.1f}% chance of repayment stress</div>',
            unsafe_allow_html=True)

tabs = st.tabs(["Overview", "AI default model", "Financial health", "Stress test", "RBI rate impact",
                "Recommendation", "Report and AI"])

# ------------------------------ OVERVIEW ------------------------------
with tabs[0]:
    k1, k5, k2, k3, k4 = st.columns(5)
    k1.metric("Credit score", f"{a['score']:.0f} / 100", help="Weighted score from five ratios")
    k5.metric("AI default probability", f"{ml['pd'] * 100:.1f}%",
              help=f"Machine-learning estimate of default within a year ({ml['grade']} AI risk)")
    k2.metric("Monthly EMI", inr(a["monthly_emi"]))
    k3.metric("Chance of repayment stress", f"{m['stress'] * 100:.1f}%", help="Share of 5,000 simulated years with DSCR below 1")
    k4.metric("Maximum safe loan", inr(safe_loan), help=f"Largest loan keeping stress at or below {target * 100:.0f}%")

    left, right = st.columns([1, 1.4])
    with left:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=a["score"], number={"suffix": " / 100"},
            title={"text": a["band"], "font": {"size": 16}},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#0C2D57"},
                   "steps": [{"range": [0, 50], "color": "#FCEBEB"}, {"range": [50, 75], "color": "#FAEEDA"},
                             {"range": [75, 100], "color": "#EAF3DE"}]}))
        gauge.update_layout(height=260, margin=dict(t=40, b=10, l=30, r=30))
        st.plotly_chart(gauge, width="stretch")
    with right:
        st.markdown("##### Summary")
        st.write(summary)
        st.markdown("##### Ratios at a glance")
        st.write(" · ".join(f"{ICON[s]} {k}" for k, s in a["status"].items()))
        agree = (a["band"].split()[0] == ml["grade"])
        st.markdown("##### Do the two methods agree?")
        st.write(f"Scorecard: **{a['band']}** · AI model: **{ml['grade']} risk**. "
                 + ("Both methods reach the same conclusion." if agree else
                    "The methods differ, so the borrower deserves a closer manual review."))

# ------------------------------ AI DEFAULT MODEL ------------------------------
with tabs[1]:
    st.markdown("##### Machine-learning default prediction")
    st.write("A logistic-regression model trained on real company data predicts the chance that this business "
             "defaults within a year, and shows which of its figures drove the prediction.")
    g = {"Low": "green", "Medium": "amber", "High": "red"}[ml["grade"]]
    st.markdown(f'<div class="verdict v-{g}"><b>{ml["pd"] * 100:.1f}% chance of default within 1 year</b>'
                f' &nbsp;·&nbsp; {ml["grade"]} AI risk &nbsp;·&nbsp; riskier than {ml["percentile"]}% of companies '
                f'in the training data</div>', unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    m1.metric("AI default probability", f"{ml['pd'] * 100:.1f}%")
    m2.metric("Compared with the average company", f"{ml['multiple']:.1f}×",
              help=f"The average default rate in the training data is {E.ML['base_rate'] * 100:.1f}%")
    m3.metric("Risk percentile", f"{ml['percentile']}th")
    st.write(E.ml_sentence(ml))

    left, right = st.columns([1.3, 1])
    with left:
        st.markdown("##### What drove the prediction")
        dr = ml["drivers"][::-1]
        fig_ml = go.Figure(go.Bar(
            y=[f"{d['name']} ({d['value']:.2f})" for d in dr], x=[d["effect"] for d in dr], orientation="h",
            marker_color=["#E24B4A" if d["effect"] > 0 else "#639922" for d in dr]))
        fig_ml.update_layout(height=260, margin=dict(t=10, b=10), xaxis_title="← lowers risk · raises risk →")
        st.plotly_chart(fig_ml, width="stretch")
    with right:
        st.markdown("##### Two independent methods")
        st.write(f"- **Rule-based scorecard:** {a['score']:.0f}/100 ({a['band'].lower()})\n"
                 f"- **AI model:** {ml['pd'] * 100:.1f}% default probability ({ml['grade'].lower()} risk)\n"
                 f"- **Monte Carlo:** {m['stress'] * 100:.1f}% chance of a repayment shortfall")
        st.caption("The Monte Carlo measures a cash shortfall in any one year, which is more common than outright "
                   "default, so its percentage is naturally higher than the AI default probability.")

    with st.expander("About the model (model card)"):
        st.markdown(f"""
- **Type:** logistic regression (machine learning), chosen because it explains each prediction.
- **Trained on:** {E.ML['trained_on']}. Indian firm-level default data is proprietary (CMIE, bank records), so a public benchmark dataset is used; a bank would retrain the same model on its own loan book.
- **Inputs:** {", ".join(E.ML_SHORT.values())}.
- **Tested on {E.ML['test_companies']:,} companies it never saw:** AUC {E.ML['test_auc']} (0.5 = guessing, 1.0 = perfect). At a 10% cut-off it flagged {E.ML['caught_pct']}% of the companies that went bankrupt, with false alarms on {E.ML['false_alarm_pct']}% of healthy ones ({E.ML['accuracy_pct']}% accuracy).
- **Limits:** trained on Polish companies; it sees only four ratios; its probability is one input to a credit officer's judgement, not a decision.
""")

# ------------------------------ FINANCIAL HEALTH ------------------------------
with tabs[2]:
    st.caption(f"Revenue ₹{c['revenue']:.0f}L · EBIT ₹{a['ebit']:.0f}L · Net profit ₹{a['net_profit']:.0f}L · "
               f"Total debt ₹{c['total_debt']:.0f}L · Equity ₹{c['equity']:.0f}L")
    cols = st.columns(5)
    for col, (k, v) in zip(cols, a["values"].items()):
        s = a["status"][k]
        with col.container(border=True):
            st.markdown(f'<div class="ratio-name">{k}</div><div class="ratio-val">{E.FORMATS[k].format(v)}</div>'
                        f'<span class="badge b-{s}">{s}</span>'
                        f'<div class="ratio-note">{E.SCORECARD[k][5]}</div>', unsafe_allow_html=True)

    st.markdown("##### What the ratios mean")
    for k, v in a["values"].items():
        st.markdown(f'<div class="interp">{ICON[a["status"][k]]} <b>{k}</b> <span class="formula">= {E.SCORECARD[k][4]}</span><br>'
                    f'{E.explain_ratio(k, v, a["status"][k])}</div>', unsafe_allow_html=True)

    st.markdown("##### How the credit score is built")
    names = list(E.SCORECARD)
    sc = go.Figure()
    sc.add_bar(y=names, x=[E.SCORECARD[k][0] for k in names], orientation="h", name="Points available",
               marker_color="#E3E8EF")
    sc.add_bar(y=names, x=[a["earned"][k] for k in names], orientation="h", name="Points earned",
               marker_color="#185FA5")
    sc.update_layout(barmode="overlay", height=260, margin=dict(t=10, b=10), yaxis=dict(autorange="reversed"),
                     legend=dict(orientation="h", y=1.15))
    st.plotly_chart(sc, width="stretch")
    st.caption("Good earns the full weight, Watch half, Weak nothing. DSCR has the largest weight because "
               "the lender's first question is whether the borrower can repay.")

# ------------------------------ STRESS TEST ------------------------------
with tabs[3]:
    st.markdown("##### 5,000 simulated next years")
    st.write("Each simulated year draws a random revenue change, a random cost level and a random move in the RBI "
             "repo rate, then recalculates DSCR with the new loan. Years left of the red line are years the "
             "business could not cover its repayments.")
    left, right = st.columns([2.2, 1])
    with left:
        fig = px.histogram(x=np.clip(dscr, None, 4), nbins=60, labels={"x": "DSCR"},
                           color_discrete_sequence=["#378ADD"])
        fig.add_vline(x=1, line_color="#A32D2D", line_dash="dash", annotation_text="Can't repay below 1.0")
        fig.update_layout(height=360, margin=dict(t=30, b=10), yaxis_title="Scenarios", bargap=0.02)
        st.plotly_chart(fig, width="stretch")
    with right:
        st.metric("Chance of repayment stress", f"{m['stress'] * 100:.1f}%")
        st.metric("95% worst-case DSCR", f"{m['worst_dscr']:.2f}x")
        st.metric("Cash flow at risk (95%)", f"₹{m['cfar']:.1f}L")
        st.metric("Expected loss", inr(expected_loss))
    with st.expander("How these numbers are calculated"):
        st.markdown(f"""
- **Revenue change:** normal distribution for the '{outlook}' outlook, lowered by {E.DEMAND_SENSITIVITY * 100:.0f}% for every 1 percentage point the repo rate rises.
- **Costs:** this year's cost-to-revenue ratio, give or take about 3 percentage points.
- **RBI repo rate:** random move in 25 bps steps for the '{stance}' view. {'Floating loans pass it straight into the EMI and existing interest.' if floating else 'This loan is fixed-rate, so only the demand effect applies.'}
- **Stress probability:** share of years with DSCR below 1. **Cash flow at risk:** expected cash flow minus the 5th-percentile cash flow (a cash-flow version of VaR).
- **Expected loss** = stress probability × {E.LGD * 100:.0f}% loss given default × loan amount.
""")

# ------------------------------ RBI RATE IMPACT ------------------------------
with tabs[4]:
    st.markdown("##### Exogenous factor: RBI monetary policy")
    st.write("The repo rate is set by the RBI, outside the business's control. MSME loans are commonly linked to it, "
             "so a rate hike raises the borrower's EMI and the interest on existing floating debt, and higher rates "
             "also cool demand.")
    r1, r2, r3 = st.columns(3)
    r1.metric("RBI repo rate", f"{repo:.2f}%", help=f"As of {E.REPO_AS_OF}")
    r2.metric("Loan rate today", f"{rate:.2f}%", help=f"Repo {repo:.2f}% + bank spread {spread:.2f}%")
    r3.metric("Expected repo move (12 months)", f"{E.RBI_STANCES[stance]['mean'] * 100:+.0f} bps",
              help=f"Average move under '{stance}'")

    df_shock = pd.DataFrame(shocks)
    bar = px.bar(df_shock, x="Repo change", y=df_shock["Stress probability"] * 100,
                 text=[f"{v * 100:.0f}%" for v in df_shock["Stress probability"]],
                 color=df_shock["Stress probability"] * 100, color_continuous_scale=["#97C459", "#EF9F27", "#E24B4A"],
                 range_color=[0, 50])
    bar.update_layout(height=320, margin=dict(t=20, b=10), yaxis_title="Chance of repayment stress (%)",
                      coloraxis_showscale=False)
    st.plotly_chart(bar, width="stretch")
    show = df_shock.copy()
    show["Repo rate"] = show["Repo rate"].map("{:.2f}%".format)
    show["Loan rate"] = show["Loan rate"].map("{:.2f}%".format)
    show["Monthly EMI"] = show["Monthly EMI"].map(inr)
    show["Median DSCR"] = show["Median DSCR"].map("{:.2f}x".format)
    show["Stress probability"] = show["Stress probability"].map(lambda v: f"{v * 100:.1f}%")
    st.dataframe(show, hide_index=True, width="stretch")
    st.caption(f"A 200 bps rise moves stress from {shocks[1]['Stress probability'] * 100:.1f}% to "
               f"{shocks[-1]['Stress probability'] * 100:.1f}%. Business outlook held at '{outlook}'.")

# ------------------------------ RECOMMENDATION ------------------------------
with tabs[5]:
    st.markdown(f'<div class="verdict v-{v_colour}"><b>{v_text}</b></div>', unsafe_allow_html=True)
    q1, q2, q3 = st.columns(3)
    q1.metric("Requested loan", inr(loan))
    q2.metric("Maximum safe loan", inr(safe_loan), help=f"Stress kept at or below {target * 100:.0f}%")
    q3.metric("Risk-based interest rate", "Not priceable" if priced_rate is None else f"{priced_rate:.1f}%",
              help=None if priced_rate is None else f"Priced on {inr(priced_amount)}, the amount we would lend")
    if priced_rate is not None and priced_amount < loan:
        st.markdown(f"The risk-based rate is priced on **{inr(priced_amount)}**, the amount the lender would actually offer.")
    st.caption(f"Maximum safe loan: the app re-runs the simulation to find the largest loan that keeps stress at or "
               f"below the lender's {target * 100:.0f}% limit. Risk-based rate = cost of funds (repo {repo:.2f}% + "
               f"{E.FUNDING_SPREAD}%) + operating cost {E.OPERATING_COST}% + expected-loss rate + margin {E.PROFIT_MARGIN}%.")

    with st.expander("Repayment schedule for the requested loan"):
        r = rate / 12 / 100
        balance, rows = loan, []
        for month in range(1, years * 12 + 1):
            interest_part = balance * r
            principal_part = a["monthly_emi"] - interest_part
            balance -= principal_part
            rows.append({"Month": month, "EMI": round(a["monthly_emi"]), "Interest": round(interest_part),
                         "Principal": round(principal_part), "Balance": round(max(balance, 0))})
        sched = pd.DataFrame(rows)
        st.write(f"Total interest over the loan: **{inr(sched['Interest'].sum())}**")
        st.area_chart(sched.set_index("Month")[["Interest", "Principal"]], height=220)
        st.dataframe(sched, hide_index=True, width="stretch", height=260)

# ------------------------------ REPORT AND AI ------------------------------
with tabs[6]:
    st.markdown("##### AI analyst")
    api_key = get_secret("GEMINI_API_KEY")
    ai_text = st.session_state.get("ai", {}).get(facts)
    if api_key:
        if st.button("Generate AI assessment", type="primary"):
            try:
                with st.spinner("The AI analyst is reading the numbers..."):
                    text, model_used = ai_explanation(api_key, facts)
                st.session_state["ai"] = {facts: text}
                st.session_state["ai_model"] = model_used
                ai_text = text
            except Exception as e:
                st.warning(f"The AI is unavailable right now. Google said: {e}")
                st.caption("401/403 usually means the key is wrong or not enabled; 429 means the free daily limit is "
                           "used up. The standard summary below is used instead.")
                st.info(summary)
        if ai_text:
            with st.container(border=True):
                st.markdown(ai_text)
            st.caption(f"Written by {st.session_state.get('ai_model', 'Gemini')} from the calculated figures only. "
                       "AI can make mistakes; check it against the numbers.")
        else:
            st.caption("Click the button for a written assessment. It will also go into the PDF report.")
    else:
        st.info(summary)
        st.caption("Standard summary. Add GEMINI_API_KEY in the app's Secrets to switch on the AI analyst.")

    st.markdown("##### Credit assessment report (PDF, 3 pages)")
    st.write("Page 1: executive summary and key results · Page 2: ratio analysis, the credit score and the AI default model · "
             "Page 3: Monte Carlo stress test, RBI rate impact and recommendation.")
    if st.button("Prepare PDF report"):
        import report
        with st.spinner("Building the report..."):
            pdf = report.build_report(dict(
                name=name, c=c, a=a, m=m, dscr=dscr, shocks=shocks, safe_loan=safe_loan,
                priced_rate=priced_rate, priced_amount=priced_amount, expected_loss=expected_loss,
                verdict=(v_colour, v_text), summary=summary, ai_text=ai_text, ml=ml,
                inputs=dict(loan=loan, years=years, rate=rate, repo=repo, spread=spread, floating=floating,
                            stance=stance, outlook=outlook, target=target)))
        st.session_state["pdf"] = (facts, pdf)
    if st.session_state.get("pdf", (None,))[0] == facts:
        st.download_button("Download report", st.session_state["pdf"][1], type="primary",
                           file_name="CreditShadow_" + "".join(ch if ch.isalnum() else "_" for ch in name) + ".pdf",
                           mime="application/pdf")

st.caption("CreditShadow is a decision-support tool. It does not approve or reject loans.")
