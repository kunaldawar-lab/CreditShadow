"""CreditShadow 3-page PDF credit assessment report."""
import io
import os
from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

import engine as E
from engine import inr

# A font that has the ₹ sign (DejaVu ships with matplotlib)
_FONT_DIR = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
pdfmetrics.registerFont(TTFont("DejaVu", os.path.join(_FONT_DIR, "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Bold", os.path.join(_FONT_DIR, "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold")

NAVY = colors.HexColor("#0C2D57")
BLUE = colors.HexColor("#185FA5")
LIGHT = colors.HexColor("#EEF4FB")
GREY = colors.HexColor("#5F5E5A")
STATUS_COLOURS = {"Good": colors.HexColor("#3B6D11"), "Watch": colors.HexColor("#854F0B"),
                  "Weak": colors.HexColor("#A32D2D")}
VERDICT_COLOURS = {"green": ("#EAF3DE", "#27500A"), "amber": ("#FAEEDA", "#633806"),
                   "red": ("#FCEBEB", "#791F1F")}

S = {
    "title": ParagraphStyle("title", fontName="DejaVu-Bold", fontSize=17, textColor=NAVY, leading=21),
    "sub": ParagraphStyle("sub", fontName="DejaVu", fontSize=8.5, textColor=GREY, leading=11),
    "h2": ParagraphStyle("h2", fontName="DejaVu-Bold", fontSize=11.5, textColor=NAVY, leading=14,
                         spaceBefore=8, spaceAfter=4),
    "body": ParagraphStyle("body", fontName="DejaVu", fontSize=8.8, leading=12.2, alignment=TA_LEFT),
    "small": ParagraphStyle("small", fontName="DejaVu", fontSize=7.4, leading=9.6, textColor=GREY),
    "cell": ParagraphStyle("cell", fontName="DejaVu", fontSize=7.8, leading=9.8),
    "cellb": ParagraphStyle("cellb", fontName="DejaVu-Bold", fontSize=7.8, leading=9.8),
}


def P(text, style="body"):
    return Paragraph(str(text), S[style])


def _table(rows, widths, header=True, zebra=True):
    data = [[c if not isinstance(c, str) else P(c, "cellb" if header and i == 0 else "cell")
             for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths)
    style = [("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#C9CED6")),
             ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), LIGHT))
    if zebra:
        for i in range(2 if header else 1, len(rows), 2):
            style.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#FAFBFC")))
    t.setStyle(TableStyle(style))
    return t


def _status(s):
    return Paragraph(f'<font color="{STATUS_COLOURS[s].hexval()}"><b>{s}</b></font>', S["cell"])


def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def _hist_chart(dscr):
    fig, ax = plt.subplots(figsize=(6.4, 1.9))
    ax.hist(np.clip(dscr, None, 4), bins=60, color="#378ADD")
    ax.axvline(1, color="#A32D2D", ls="--", lw=1.4, label="DSCR = 1.0 (cannot repay below)")
    ax.set_xlabel("DSCR in a simulated year", fontsize=8)
    ax.set_ylabel("Scenarios", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7, frameon=False)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    return _png(fig)


def _score_chart(a):
    names = list(E.SCORECARD)
    earned = [a["earned"][k] for k in names]
    weights = [E.SCORECARD[k][0] for k in names]
    fig, ax = plt.subplots(figsize=(6.4, 1.9))
    y = np.arange(len(names))
    ax.barh(y, weights, color="#E3E8EF", label="Points available")
    ax.barh(y, earned, color="#185FA5", label="Points earned")
    ax.set_yticks(y, names, fontsize=7.5)
    ax.invert_yaxis()
    ax.tick_params(axis="x", labelsize=7)
    ax.legend(fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    return _png(fig)


def _shock_chart(rows):
    fig, ax = plt.subplots(figsize=(6.4, 1.9))
    x = [r["Repo change"] for r in rows]
    yv = [r["Stress probability"] * 100 for r in rows]
    bars = ax.bar(x, yv, color=["#97C459" if v < 15 else "#EF9F27" if v < 35 else "#E24B4A" for v in yv])
    for b, v in zip(bars, yv):
        ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.0f}%", ha="center", fontsize=7)
    ax.set_ylabel("Stress probability", fontsize=7.5)
    ax.set_xlabel("Change in RBI repo rate over the next year", fontsize=7.5)
    ax.set_ylim(0, max(yv + [10]) * 1.2)
    ax.tick_params(labelsize=7)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    return _png(fig)


def _md(text):
    """Gemini's **bold** markdown to PDF bold, keeping paragraphs."""
    import re
    from xml.sax.saxutils import escape
    t = escape(text.strip())
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = t.replace("*", "")
    t = re.sub(r"\n\s*\n", "<br/><br/>", t)
    return t.replace("\n", "<br/>")


def _price_text(ctx):
    if ctx["priced_rate"] is None:
        return "Not priceable (no safe amount)"
    return f"{ctx['priced_rate']:.1f}% on {inr(ctx['priced_amount'])}"


def _page_frame(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(NAVY)
    canvas.rect(0, A4[1] - 9 * mm, A4[0], 9 * mm, fill=1, stroke=0)
    canvas.setFillColor(colors.white)
    canvas.setFont("DejaVu-Bold", 8.5)
    canvas.drawString(15 * mm, A4[1] - 6 * mm, "CreditShadow · MSME Credit Assessment")
    canvas.setFont("DejaVu", 7.5)
    canvas.drawRightString(A4[0] - 15 * mm, A4[1] - 6 * mm, f"Prepared {date.today():%d %b %Y}")
    canvas.setFillColor(GREY)
    canvas.drawString(15 * mm, 8 * mm, "Decision-support output. Not a loan approval or rejection.")
    canvas.drawRightString(A4[0] - 15 * mm, 8 * mm, f"Page {doc.page} of 3")
    canvas.restoreState()


def build_report(ctx):
    """ctx: dict with name, c, a, m, inputs, dscr, shocks, safe_loan, priced_rate, verdict, summary, ai_text."""
    c, a, m, inp = ctx["c"], ctx["a"], ctx["m"], ctx["inputs"]
    W = A4[0] - 30 * mm
    colour, vtext = ctx["verdict"]
    bg, fg = VERDICT_COLOURS[colour]
    story = []

    # ====================== PAGE 1: EXECUTIVE SUMMARY ======================
    story += [Spacer(1, 4), P("Credit Assessment Report", "title"),
              P(f"{ctx['name']} · Requested loan {inr(inp['loan'])} for {inp['years']} years", "sub"),
              Spacer(1, 8)]

    banner = Table([[P(f'<font color="{fg}" size="12"><b>{vtext}</b></font>'),
                     P(f'<para alignment="right"><font color="{fg}" size="12"><b>Score {a["score"]:.0f}/100 · {a["band"]}</b></font></para>')]],
                   colWidths=[W * 0.6, W * 0.4])
    banner.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(bg)),
                                ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                                ("LEFTPADDING", (0, 0), (-1, -1), 10)]))
    story += [banner, Spacer(1, 8)]

    story += [P("1. Loan request and market conditions", "h2"),
              _table([["Item", "Detail", "Item", "Detail"],
                      ["Borrower", ctx["name"], "Loan amount", inr(inp['loan'])],
                      ["Tenure", f"{inp['years']} years", "Interest rate",
                       f"{inp['rate']:.2f}% (repo {inp['repo']:.2f}% + spread {inp['spread']:.2f}%)"],
                      ["Rate type", "Floating, linked to RBI repo" if inp["floating"] else "Fixed",
                       "Monthly EMI", inr(a['monthly_emi'])],
                      ["RBI policy view", inp["stance"], "Business outlook", inp["outlook"]]],
                     [W * 0.17, W * 0.33, W * 0.17, W * 0.33])]

    story += [P("2. Key results", "h2"),
              _table([["Measure", "Result", "What it means"],
                      ["Credit score", f"{a['score']:.0f} / 100 ({a['band']})",
                       "Weighted score from five financial ratios (page 2)."],
                      ["AI default probability", f"{ctx['ml']['pd'] * 100:.1f}% ({ctx['ml']['grade']} AI risk)",
                       f"Machine-learning estimate of default within a year; riskier than {ctx['ml']['percentile']}% "
                       "of the companies the model learned from (page 2)."],
                      ["DSCR with new loan", f"{a['values']['DSCR with new loan']:.2f}x",
                       "Cash available for every ₹1 of yearly loan repayments, using this year's figures."],
                      ["Chance of repayment stress", f"{m['stress'] * 100:.1f}%",
                       "Share of 5,000 simulated next years in which cash flow cannot cover repayments."],
                      ["95% worst-case DSCR", f"{m['worst_dscr']:.2f}x",
                       "In the worst 5% of simulated years, DSCR falls to this level or lower."],
                      ["Cash flow at risk (95%)", f"₹{m['cfar']:.1f} lakh",
                       "How far cash flow can fall below its expected level, with 95% confidence."],
                      ["Expected loss", inr(ctx['expected_loss']),
                       "Stress probability × 45% loss given default × loan amount."],
                      ["Maximum safe loan", inr(ctx['safe_loan']),
                       f"Largest loan that keeps stress probability at or below {inp['target'] * 100:.0f}%."],
                      ["Risk-based interest rate",
                       _price_text(ctx),
                       "The rate that covers funding cost, operating cost, expected loss and margin on the amount we would lend."]],
                     [W * 0.24, W * 0.2, W * 0.56])]

    if ctx.get("ai_text"):
        story += [P("3. AI analyst commentary", "h2"),
                  P("<i>Written by the Gemini AI analyst from the calculated figures above.</i>", "small"),
                  P(_md(ctx["ai_text"]))]
    else:
        story += [P("3. Assessment in plain English", "h2"), P(ctx["summary"])]
    if not ctx.get("ai_text"):
        story += [Spacer(1, 6), P("4. How to read this report", "h2"),
                  P("Page 2 explains the business's current financial health, ratio by ratio, how the credit "
                    "score is built, and what the AI default model predicts. Page 3 tests the business against an "
                    "uncertain future: a Monte Carlo simulation of 5,000 possible next years, the effect of RBI "
                    "interest-rate changes, and the resulting loan recommendation.")]
    story.append(PageBreak())

    # ====================== PAGE 2: FINANCIAL ANALYSIS ======================
    story += [P("Financial health analysis", "title"),
              P(f"Revenue ₹{c['revenue']:.0f} lakh · EBIT ₹{a['ebit']:.0f} lakh · Net profit ₹{a['net_profit']:.0f} lakh "
                f"· Total debt ₹{c['total_debt']:.0f} lakh · Equity ₹{c['equity']:.0f} lakh", "sub"),
              P("5. Ratio analysis", "h2")]
    rows = [["Ratio", "Formula", "Value", "Benchmark", "Status"]]
    for k, v in a["values"].items():
        rows.append([k, E.SCORECARD[k][4], E.FORMATS[k].format(v), E.SCORECARD[k][5], _status(a["status"][k])])
    story.append(_table(rows, [W * 0.17, W * 0.38, W * 0.1, W * 0.22, W * 0.13]))

    story += [P("6. What each ratio tells us", "h2")]
    for k, v in a["values"].items():
        story.append(P(f"<b>{k}</b> ({a['status'][k]}): {E.explain_ratio(k, v, a['status'][k])}"))
        story.append(Spacer(1, 2))

    story += [P("7. How the credit score is built", "h2"),
              P("Each ratio is given a weight that reflects how much it matters to a lender. A ratio rated Good earns "
                "its full weight, Watch earns half and Weak earns nothing. DSCR carries the most weight (30) because "
                "a lender's first question is whether the borrower can repay. Score bands: 75–100 low risk, "
                "50–74 medium risk, below 50 high risk.")]
    srows = [["Ratio", "Weight", "Status", "Points earned"]]
    for k in E.SCORECARD:
        srows.append([k, str(E.SCORECARD[k][0]), _status(a["status"][k]), f"{a['earned'][k]:.1f}"])
    srows.append(["Total", "100", "", f"{a['score']:.1f}"])
    story += [_table(srows, [W * 0.4, W * 0.15, W * 0.2, W * 0.25])]

    ml = ctx["ml"]
    story += [P("8. AI default model (machine learning)", "h2"),
              P(f"A logistic-regression model trained on {E.ML['trained_on']} estimates the chance of default within a "
                f"year. Tested on {E.ML['test_companies']:,} companies it had not seen, it scored an AUC of "
                f"{E.ML['test_auc']} (0.5 = guessing, 1.0 = perfect). It is an independent check on the scorecard above."),
              Spacer(1, 3)]
    drows = [["Model input", "This business", "Effect on risk"]]
    for d in ml["drivers"]:
        eff = "raises" if d["effect"] > 0.05 else "lowers" if d["effect"] < -0.05 else "neutral"
        col = {"raises": "#A32D2D", "lowers": "#3B6D11", "neutral": "#5F5E5A"}[eff]
        drows.append([d["name"], f"{d['value']:.3f}", Paragraph(f'<font color="{col}"><b>{eff}</b></font>', S["cell"])])
    story += [_table(drows, [W * 0.5, W * 0.2, W * 0.3]), Spacer(1, 4),
              P(f"<b>Result:</b> {E.ml_sentence(ml)} The scorecard rates the business {a['band'].lower()} and the AI "
                f"model rates it {ml['grade'].lower()} risk"
                + (", so the two methods agree." if a['band'].split()[0] == ml['grade'] else
                   "; because they differ, a closer manual review is advised."))]
    story.append(PageBreak())

    # ====================== PAGE 3: RISK, RBI AND RECOMMENDATION ======================
    story += [P("Risk under uncertainty", "title"),
              P(f"Monte Carlo simulation · RBI repo rate {inp['repo']:.2f}% as of {E.REPO_AS_OF} · "
                f"policy view: {inp['stance']}", "sub"),
              P("9. Monte Carlo stress test", "h2"),
              P("Ratios describe this year. To test next year, the model simulates 5,000 possible years. In each one it "
                "draws a random revenue change (based on the business outlook), a random cost level, and a random move "
                "in the RBI repo rate, then recalculates DSCR including the new loan. Years to the left of the red line "
                f"are years in which the business could not cover its repayments: {m['stress'] * 100:.1f}% of them."),
              Image(_hist_chart(ctx["dscr"]), width=W * 0.9, height=W * 0.9 * 1.9 / 6.4)]

    story += [P("10. Exogenous factor: RBI interest rates", "h2"),
              P("MSME loans are commonly linked to the RBI repo rate, so when RBI raises rates, the borrower's EMI and the "
                "interest on its existing floating-rate debt rise too, and higher rates also cool demand for its products. "
                "The table below holds the business outlook fixed and moves the repo rate by set amounts.")]
    srows = [["Repo change", "Repo rate", "Loan rate", "Monthly EMI", "Median DSCR", "Stress probability"]]
    for r in ctx["shocks"]:
        srows.append([r["Repo change"], f"{r['Repo rate']:.2f}%", f"{r['Loan rate']:.2f}%", inr(r['Monthly EMI']),
                      f"{r['Median DSCR']:.2f}x", f"{r['Stress probability'] * 100:.1f}%"])
    base = ctx["shocks"][1]["Stress probability"] * 100
    top = ctx["shocks"][-1]["Stress probability"] * 100
    story += [_table(srows, [W / 6] * 6), Spacer(1, 3),
              Image(_shock_chart(ctx["shocks"]), width=W * 0.72, height=W * 0.72 * 1.9 / 6.4),
              P(f"A 200 bps rise in the repo rate moves the chance of repayment stress from {base:.1f}% to {top:.1f}%."
                + ("" if inp["floating"] else " (This loan is fixed-rate, so only the demand effect applies.)"))]

    rec = [P("11. Recommendation", "h2"),
           _table([["Maximum safe loan", "Risk-based rate", "Indication"],
                   [inr(ctx['safe_loan']), _price_text(ctx), vtext]],
                  [W * 0.3, W * 0.3, W * 0.4]),
           Spacer(1, 3),
           P(f"Risk-based rate = cost of funds (repo {inp['repo']:.2f}% + {E.FUNDING_SPREAD}%) + operating cost "
             f"{E.OPERATING_COST}% + expected-loss rate (stress probability × 45% LGD) + margin {E.PROFIT_MARGIN}%.",
             "small")]
    story.append(KeepTogether(rec))
    story += [P("12. Assumptions and limitations", "h2"),
              P("Sample companies are fictional. Scorecard weights, cut-offs, simulation ranges, the 45% loss given default "
                "and the pricing components are illustrative project assumptions, not a lending standard. 'Stress' "
                "(DSCR below 1) is used as a stand-in for default. The model looks one year ahead only. The AI model is trained on "
                "Polish company data because Indian firm-level default data is proprietary; a lender would retrain it on its own loans. CreditShadow "
                "supports a credit officer's judgement; it does not approve or reject loans.", "small")]

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm,
                            topMargin=14 * mm, bottomMargin=14 * mm,
                            title=f"CreditShadow report – {ctx['name']}", author="CreditShadow")
    doc.build(story, onFirstPage=_page_frame, onLaterPages=_page_frame)
    return buf.getvalue()
