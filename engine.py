"""CreditShadow calculation engine.

All the finance lives here: ratios, credit score, EMI, the Monte Carlo
stress test with the RBI repo-rate factor, VaR and the loan recommendation.
Figures are in ₹ lakh unless a name says otherwise.
"""
import json
import os

import numpy as np

# ===================== SAMPLE DATA (₹ lakh, fictional) =====================
SAMPLES = {
    "ABC Manufacturing": dict(revenue=500, operating_expenses=420, interest=12, tax=17, depreciation=15,
                              current_assets=180, current_liabilities=100, total_debt=120, equity=300,
                              annual_debt_service=40, total_assets=500),
    "Bright Traders": dict(revenue=300, operating_expenses=270, interest=10, tax=5, depreciation=6,
                           current_assets=110, current_liabilities=90, total_debt=150, equity=120,
                           annual_debt_service=25, total_assets=340),
    "Sunrise Enterprises": dict(revenue=150, operating_expenses=142, interest=9, tax=0, depreciation=4,
                                current_assets=40, current_liabilities=55, total_debt=110, equity=40,
                                annual_debt_service=30, total_assets=195),
}

FIELD_LABELS = {
    "revenue": "Revenue", "operating_expenses": "Operating expenses", "interest": "Interest expense",
    "tax": "Tax", "depreciation": "Depreciation", "current_assets": "Current assets",
    "current_liabilities": "Current liabilities", "total_debt": "Total debt", "equity": "Equity",
    "annual_debt_service": "Existing yearly loan repayments",
    "total_assets": "Total assets",
}

# ===================== EXOGENOUS FACTOR: RBI POLICY =====================
# RBI repo rate after the MPC meeting of 2-4 December 2026. Update when RBI changes it.
CURRENT_REPO = 6.00
REPO_AS_OF = "4 Dec 2026"

# Expected change in the repo rate over the next 12 months, in percentage points.
RBI_STANCES = {
    "Calibrated tightening (current)": {"mean": 0.50, "sd": 0.50},
    "Neutral": {"mean": 0.00, "sd": 0.35},
    "Easing": {"mean": -0.50, "sd": 0.50},
}
# Rate hikes also cool demand: each +1 percentage point on the repo rate
# trims expected revenue growth by this much (illustrative assumption).
DEMAND_SENSITIVITY = 0.01

# ===================== BUSINESS-CYCLE OUTLOOK =====================
OUTLOOKS = {
    "Stable": {"growth_mean": 0.05, "growth_sd": 0.10},
    "Slowdown": {"growth_mean": 0.00, "growth_sd": 0.15},
    "Recession": {"growth_mean": -0.10, "growth_sd": 0.20},
}

# ===================== SCORECARD =====================
# name: (weight, direction, good cut-off, weak cut-off, formula, benchmark text)
SCORECARD = {
    "Current ratio": (15, "higher", 1.5, 1.0, "Current assets ÷ Current liabilities", "≥ 1.5 good · < 1.0 weak"),
    "Debt to equity": (20, "lower", 1.0, 2.0, "Total debt ÷ Equity", "≤ 1.0 good · > 2.0 weak"),
    "Net profit margin": (15, "higher", 8.0, 0.0, "Net profit ÷ Revenue × 100", "≥ 8% good · < 0% weak"),
    "Interest coverage": (20, "higher", 3.0, 1.5, "EBIT ÷ Interest expense", "≥ 3x good · < 1.5x weak"),
    "DSCR with new loan": (30, "higher", 1.25, 1.0,
                           "(Net profit + Depreciation + Interest) ÷ (Existing repayments + New loan EMI × 12)",
                           "≥ 1.25x good · < 1.0x weak"),
}
POINTS = {"Good": 1.0, "Watch": 0.5, "Weak": 0.0}
FORMATS = {"Current ratio": "{:.2f}", "Debt to equity": "{:.2f}", "Net profit margin": "{:.1f}%",
           "Interest coverage": "{:.2f}x", "DSCR with new loan": "{:.2f}x"}

LGD = 0.45            # loss given default, unsecured (illustrative)
FUNDING_SPREAD = 2.0  # bank's cost of funds = repo + this (illustrative)
OPERATING_COST = 2.0
PROFIT_MARGIN = 1.5


def inr(amount):
    """Indian digit grouping: 1000000 -> ₹10,00,000."""
    neg = amount < 0
    s = f"{abs(round(amount)):d}"
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        s = ",".join(parts) + "," + tail
    return ("-₹" if neg else "₹") + s


def emi(loan, annual_rate, years):
    r = np.asarray(annual_rate, dtype=float) / 12 / 100
    n = years * 12
    return loan * r * (1 + r) ** n / ((1 + r) ** n - 1)


def label(value, direction, good, weak):
    if direction == "higher":
        return "Good" if value >= good else "Watch" if value >= weak else "Weak"
    return "Good" if value <= good else "Watch" if value <= weak else "Weak"


def risk_band(score):
    return "Low risk" if score >= 75 else "Medium risk" if score >= 50 else "High risk"


def analyse(c, loan, rate, years):
    """Today's figures: ratios, labels, score."""
    ebit = c["revenue"] - c["operating_expenses"]
    net_profit = ebit - c["interest"] - c["tax"]
    cash_available = net_profit + c["depreciation"] + c["interest"]
    monthly_emi = float(emi(loan, rate, years))
    new_repayment = monthly_emi * 12 / 100000
    values = {
        "Current ratio": c["current_assets"] / c["current_liabilities"],
        "Debt to equity": c["total_debt"] / c["equity"],
        "Net profit margin": net_profit / c["revenue"] * 100,
        "Interest coverage": ebit / c["interest"],
        "DSCR with new loan": cash_available / (c["annual_debt_service"] + new_repayment),
    }
    status = {k: label(v, SCORECARD[k][1], SCORECARD[k][2], SCORECARD[k][3]) for k, v in values.items()}
    earned = {k: SCORECARD[k][0] * POINTS[status[k]] for k in values}
    score = sum(earned.values())
    return dict(ebit=ebit, net_profit=net_profit, cash_available=cash_available, monthly_emi=monthly_emi,
                values=values, status=status, earned=earned, score=score, band=risk_band(score),
                dscr_today=cash_available / c["annual_debt_service"])


def monte_carlo(c, loan, repo, spread, years, outlook, stance, floating=True,
                n=5000, seed=42, fixed_repo_change=None):
    """Simulate next year n times. Returns cash available, DSCR and the repo change in each run."""
    rng = np.random.default_rng(seed)
    o, s = OUTLOOKS[outlook], RBI_STANCES[stance]

    # 1. Exogenous factor: where the RBI repo rate goes (in 25 bps steps)
    if fixed_repo_change is None:
        repo_change = np.round(rng.normal(s["mean"], s["sd"], n) / 0.25) * 0.25
    else:
        repo_change = np.full(n, float(fixed_repo_change))
        rng.normal(0, 1, n)  # keep the random stream aligned with the normal run

    # 2. Demand: business cycle, slightly weaker when rates rise
    growth = rng.normal(o["growth_mean"], o["growth_sd"], n) - DEMAND_SENSITIVITY * repo_change
    revenue = c["revenue"] * (1 + growth)
    cost_ratio = rng.normal(c["operating_expenses"] / c["revenue"], 0.03, n)
    ebit = revenue * (1 - cost_ratio)

    # 3. Interest on existing debt moves with the repo rate if loans are floating
    pass_through = repo_change if floating else np.zeros(n)
    interest = c["interest"] + c["total_debt"] * pass_through / 100
    pbt = ebit - interest
    net_profit = pbt - np.where(pbt > 0, 0.25 * pbt, 0)
    cash = net_profit + c["depreciation"] + interest

    # 4. New loan EMI at repo + spread (+ the change, if floating)
    loan_rate = repo + spread + pass_through
    debt_service = (c["annual_debt_service"] + c["total_debt"] * pass_through / 100
                    + emi(loan, loan_rate, years) * 12 / 100000)
    return cash, cash / debt_service, repo_change


def risk_metrics(cash, dscr):
    stress = float((dscr < 1).mean())
    return dict(stress=stress, worst_dscr=float(np.percentile(dscr, 5)), expected_cash=float(cash.mean()),
                worst_cash=float(np.percentile(cash, 5)),
                cfar=float(cash.mean() - np.percentile(cash, 5)))


def rate_shock_table(c, loan, repo, spread, years, outlook, stance, floating):
    """Stress probability if the repo rate moved by a fixed amount (rate-shock sensitivity)."""
    rows = []
    for shock in [-0.50, 0.0, 0.50, 1.00, 2.00]:
        cash, dscr, _ = monte_carlo(c, loan, repo, spread, years, outlook, stance, floating,
                                    fixed_repo_change=shock)
        new_rate = repo + spread + (shock if floating else 0)
        rows.append({"Repo change": f"{shock * 100:+.0f} bps", "Repo rate": repo + shock,
                     "Loan rate": new_rate, "Monthly EMI": float(emi(loan, new_rate, years)),
                     "Median DSCR": float(np.median(dscr)), "Stress probability": float((dscr < 1).mean())})
    return rows


def max_safe_loan(c, repo, spread, years, outlook, stance, floating, target, upper=50000000):
    def stress(amount):
        _, d, _ = monte_carlo(c, amount, repo, spread, years, outlook, stance, floating, n=2000)
        return (d < 1).mean()
    if stress(1) > target:
        return 0
    low, high = 0, upper
    for _ in range(30):
        mid = (low + high) / 2
        if stress(mid) <= target:
            low = mid
        else:
            high = mid
    return int(low // 10000 * 10000)


def pricing(c, loan, safe_loan, repo, spread, years, outlook, stance, floating):
    """Price the loan at the amount we would actually lend: the request, capped at the safe limit."""
    if safe_loan == 0:
        return None, 0
    amount = min(loan, safe_loan)
    _, d, _ = monte_carlo(c, amount, repo, spread, years, outlook, stance, floating)
    return risk_based_rate(float((d < 1).mean()), repo), amount


def risk_based_rate(stress, repo):
    """Cost of funds (repo + funding spread) + operating cost + expected-loss rate + margin."""
    return repo + FUNDING_SPREAD + OPERATING_COST + stress * LGD * 100 + PROFIT_MARGIN


def verdict(safe_loan, loan):
    if safe_loan == 0:
        return "red", "No new loan advisable"
    if loan <= safe_loan:
        return "green", "Requested loan is within the safe limit"
    return "amber", "Reduce the loan or add security"


# ===================== PLAIN-ENGLISH EXPLANATIONS =====================
def explain_ratio(name, value, status):
    v = FORMATS[name].format(value)
    text = {
        "Current ratio": {
            "Good": f"At {v}, short-term assets comfortably cover bills due within a year.",
            "Watch": f"At {v}, short-term assets only just cover short-term bills, leaving a thin buffer.",
            "Weak": f"At {v}, short-term bills exceed short-term assets, so the business may struggle to pay suppliers on time."},
        "Debt to equity": {
            "Good": f"At {v}, the business is funded mainly by its owners rather than lenders.",
            "Watch": f"At {v}, borrowing is higher than owners' money; more debt would add pressure.",
            "Weak": f"At {v}, the business relies heavily on borrowed money, which leaves little room for further loans."},
        "Net profit margin": {
            "Good": f"It keeps {v} of every rupee of sales as profit, a healthy cushion.",
            "Watch": f"It keeps {v} of sales as profit; positive but thin, so a cost increase could wipe it out.",
            "Weak": f"At {v}, the business is making a loss on its sales."},
        "Interest coverage": {
            "Good": f"Operating profit covers interest {v}, so interest costs are well under control.",
            "Watch": f"Operating profit covers interest {v}; adequate, but a rate rise would squeeze it.",
            "Weak": f"Operating profit covers interest only {v}, so the business cannot comfortably pay its interest."},
        "DSCR with new loan": {
            "Good": f"After the new loan, cash flow covers all repayments {v}, a comfortable margin.",
            "Watch": f"After the new loan, cash flow covers repayments {v}; it can pay, but with little to spare.",
            "Weak": f"After the new loan, cash flow covers only {v} of repayments, so it could not repay in full."},
    }
    return text[name][status]


def standard_summary(name, a, m, safe_loan, loan, target, repo, stance, ml=None):
    def low(k):
        return k.replace("DSCR", "§").lower().replace("§", "DSCR")
    good = [low(k) for k, s in a["status"].items() if s == "Good"]
    weak = [low(k) for k, s in a["status"].items() if s == "Weak"]
    t = f"{name} scores {a['score']:.0f}/100 ({a['band'].lower()}). "
    if good:
        t += "Its strengths are " + _join(good) + ". "
    if weak:
        t += "Weak areas are " + _join(weak) + ". "
    t += (f"With the RBI repo rate at {repo:.2f}% and a '{stance.split(' (')[0].lower()}' outlook for rates, "
          f"the business fails to cover its repayments in {m['stress'] * 100:.0f}% of 5,000 simulated next years. ")
    colour, text = verdict(safe_loan, loan)
    if safe_loan == 0:
        t += (f"Its risk is above the lender's {target * 100:.0f}% limit even before the new loan, "
              "so no new loan is advisable at this stage.")
    elif colour == "amber":
        t += (f"The requested {inr(loan)} is above the recommended maximum of {inr(safe_loan)}; "
              "a smaller loan or added security would bring the risk within limits.")
    else:
        t += f"The requested {inr(loan)} is within the recommended maximum of {inr(safe_loan)}."
    if ml:
        t += " " + ml_sentence(ml)
    return t


# ===================== AI: MACHINE-LEARNING DEFAULT MODEL =====================
# Logistic regression trained on a public dataset of 5,910 real companies, 410 of which
# went bankrupt within a year (UCI Polish companies bankruptcy data). See ml_model.json.
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ml_model.json")) as _f:
    ML = json.load(_f)

ML_PHRASE = {  # (raises risk, lowers risk)
    "X2": ("high liabilities relative to assets", "moderate liabilities relative to assets"),
    "X3": ("thin working capital", "healthy working capital"),
    "X23": ("a low profit margin", "a good profit margin"),
    "X26": ("low cash profit relative to debt", "strong cash profit relative to debt"),
}
ML_SHORT = {"X2": "Liabilities ÷ total assets", "X3": "Working capital ÷ total assets",
            "X23": "Net profit ÷ sales", "X26": "(Net profit + depreciation) ÷ total liabilities"}


def ml_features(c, a):
    total_liabilities = c["total_assets"] - c["equity"]
    return {
        "X2": total_liabilities / c["total_assets"],
        "X3": (c["current_assets"] - c["current_liabilities"]) / c["total_assets"],
        "X23": a["net_profit"] / c["revenue"],
        "X26": (a["net_profit"] + c["depreciation"]) / total_liabilities,
    }


def ml_predict(c, a):
    """AI default probability (1 year), its percentile rank and what drove it."""
    feats = ml_features(c, a)
    x = np.array([feats[f] for f in ML["features"]], dtype=float)
    x = np.clip(x, ML["clip_low"], ML["clip_high"])
    z = (x - np.array(ML["mean"])) / np.array(ML["std"])
    contrib = z * np.array(ML["coef"])
    pd_ = float(1 / (1 + np.exp(-(ML["intercept"] + contrib.sum()))))
    percentile = int(np.searchsorted(ML["score_percentiles"], pd_))
    grade = "Low" if percentile < 50 else "Medium" if percentile < 80 else "High"
    drivers = sorted([{"feature": f, "name": ML_SHORT[f], "value": feats[f], "effect": float(v)}
                      for f, v in zip(ML["features"], contrib)], key=lambda d: -abs(d["effect"]))
    return dict(pd=pd_, percentile=min(percentile, 100), grade=grade, drivers=drivers,
                multiple=pd_ / ML["base_rate"])


def _join(items):
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def ml_sentence(ml):
    up = [ML_PHRASE[d["feature"]][0] for d in ml["drivers"] if d["effect"] > 0.05]
    down = [ML_PHRASE[d["feature"]][1] for d in ml["drivers"] if d["effect"] < -0.05]
    t = (f"The AI model estimates a {ml['pd'] * 100:.1f}% chance of default within a year, "
         f"higher than {ml['percentile']}% of the 5,910 companies it learned from ({ml['grade'].lower()} AI risk). ")
    if up:
        t += "The main warning signs are " + _join(up) + ". "
    if down:
        t += "Working in its favour: " + _join(down) + "."
    return t.strip()
