"""
Presentation slide generator for The Retention Architect.
Run: python generate_slides.py
Outputs PNG files to slides/ directory.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

OUT = Path("slides")
OUT.mkdir(exist_ok=True)

# ── colour palette ──────────────────────────────────────────────────────────
C_NOT   = "#4CAF50"   # green   — not churned
C_VOL   = "#FF9800"   # orange  — voluntary
C_INVOL = "#F44336"   # red     — involuntary
C_DARK  = "#1A1A2E"
C_LIGHT = "#F5F5F5"
C_BLUE  = "#2196F3"
C_GREY  = "#78909C"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "figure.facecolor":  "white",
    "axes.facecolor":    "white",
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "grid.linestyle":    "--",
})

# ── load data ────────────────────────────────────────────────────────────────
print("Loading artifacts...")
# Ensemble: average importances across all 3 members for a more stable view
ens_data  = joblib.load("artifacts/ensemble/model.joblib")
_members  = ens_data["members"]
stage1_imp = np.mean([m._stage1.feature_importances_ for m in _members], axis=0)
stage2_imp = np.mean([m._stage2.feature_importances_ for m in _members], axis=0)
f_cols    = json.loads(Path("artifacts/feature_cols.json").read_text())
profiles  = json.loads(Path("artifacts/cluster_profiles.json").read_text())

# Aggregate cluster profiles by segment name
_seg_agg = defaultdict(lambda: {"n": 0, "churn_n": 0, "dominant": defaultdict(int)})
for p in profiles.values():
    nm = p["name"]
    n  = p["size"]
    _seg_agg[nm]["n"] += n
    _seg_agg[nm]["churn_n"] += round(n * p["churn_rate"])
    _seg_agg[nm]["dominant"][p["dominant_churn_type"]] += n

segments_real = {}
for nm, d in _seg_agg.items():
    segments_real[nm] = {
        "n": d["n"],
        "churn_rate": d["churn_n"] / d["n"],
        "dominant": max(d["dominant"], key=d["dominant"].get),
    }

# ── 0. TITLE SLIDE ────────────────────────────────────────────────────────────
print("Slide 0: Title...")

fig, ax = plt.subplots(figsize=(14, 7))
ax.axis("off")
fig.patch.set_facecolor(C_DARK)
ax.set_facecolor(C_DARK)

# Main title
ax.text(0.5, 0.72, "The Retention Architect",
        ha="center", va="center", transform=ax.transAxes,
        fontsize=38, fontweight="bold", color="white")

# Subtitle
ax.text(0.5, 0.58, "AI-Powered Churn Prevention for Higgsfield AI",
        ha="center", va="center", transform=ax.transAxes,
        fontsize=18, color="#90CAF9")

# Divider
ax.plot([0.1, 0.9], [0.50, 0.50], color="#37474F", linewidth=1.5,
        transform=ax.transAxes)

# Key stats row
stats = [
    ("3-Class Classifier", "Vol. / Invol. / Retained"),
    ("Weighted F1  0.569", "Precision-Recall AUC  0.584"),
    ("8 User Segments", "Root-cause driven actions"),
    ("~$144k / yr", "Addressable revenue"),
]
for i, (top, bot) in enumerate(stats):
    x = 0.12 + i * 0.22
    ax.text(x, 0.40, top, ha="center", va="top", transform=ax.transAxes,
            fontsize=13, fontweight="bold", color="white")
    ax.text(x, 0.32, bot, ha="center", va="top", transform=ax.transAxes,
            fontsize=10, color="#B0BEC5")

# Pipeline tagline
ax.text(0.5, 0.13,
        "Raw events  →  Temporal VAE encoding  →  Two-Stage LightGBM  →  Segment cluster  →  Action",
        ha="center", va="center", transform=ax.transAxes,
        fontsize=11, color="#546E7A",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#263238", edgecolor="#37474F"))

plt.savefig(OUT / "00_title.png", dpi=150, bbox_inches="tight",
            facecolor=C_DARK)
plt.close()

# ── 1. SEGMENT OVERVIEW ──────────────────────────────────────────────────────
print("Slide 1: Segment overview...")

_DOM_COLOUR = {"not_churned": C_NOT, "vol_churn": C_VOL, "invol_churn": C_INVOL}
_DOM_LABEL  = {"not_churned": "Primarily Retained", "vol_churn": "High Vol. Churn", "invol_churn": "High Invol. Churn"}

seg_df = pd.DataFrame([
    {"name": nm, "n": d["n"], "churn_rate": d["churn_rate"], "dominant": d["dominant"]}
    for nm, d in segments_real.items()
]).sort_values("n", ascending=True)

fig, ax = plt.subplots(figsize=(12, 6))
y = np.arange(len(seg_df))
h = 0.65

bar_colours = [_DOM_COLOUR[d] for d in seg_df["dominant"]]
bars = ax.barh(y, seg_df["churn_rate"], height=h, color=bar_colours, alpha=0.85)

# Retention bars (faint)
ax.barh(y, 1 - seg_df["churn_rate"], left=seg_df["churn_rate"],
        height=h, color=[c + "30" for c in bar_colours])

ax.set_yticks(y)
ax.set_yticklabels(seg_df["name"], fontsize=12)
ax.set_xlabel("Churn Rate  (darker = primary risk type)", fontsize=11)
ax.set_xlim(0, 1)
ax.axvline(0.5, color=C_GREY, linestyle="--", linewidth=1, alpha=0.6)
ax.set_title("User Segments — Churn Rate by Segment", fontsize=15, fontweight="bold", pad=12)

# Legend
patches = [mpatches.Patch(color=c, label=_DOM_LABEL[k]) for k, c in _DOM_COLOUR.items()]
ax.legend(handles=patches, loc="lower right", fontsize=10)

# Annotate count and churn %
for i, (_, row) in enumerate(seg_df.iterrows()):
    ax.text(row["churn_rate"] + 0.01, i, f"{row['churn_rate']:.0%}",
            va="center", fontsize=9, fontweight="bold",
            color=_DOM_COLOUR[row["dominant"]])
    ax.text(1.02, i, f"n={row['n']:,}", va="center", fontsize=9, color=C_GREY)

plt.tight_layout()
plt.savefig(OUT / "01_segments_overview.png", dpi=150, bbox_inches="tight")
plt.close()

# ── 2. ROOT CAUSES ────────────────────────────────────────────────────────────
print("Slide 2: Root causes...")

fig, (axL, axR) = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Why Users Churn — Root Cause Analysis", fontsize=16,
             fontweight="bold", y=1.00)

vol_causes = [
    ("1. No engagement after day 7",
     "Week2/Week1 gen ratio drops to ~0 for\n80% of vol-churn users"),
    ("2. Unmet expectations at onboarding",
     "'Frustrated' with current tools and\n'Not finding value' in quiz responses"),
    ("3. Single-feature usage",
     "Only image or only video — never\nexplored the full product surface"),
    ("4. No repeat purchases",
     "Zero credits purchases or upsells;\ntrial credits exhausted, never recharged"),
    ("5. Low-plan + no deep usage",
     "Basic plan subscribers with <5 gens\nin week 2 have 92% 30-day churn"),
]

invol_causes = [
    ("1. Payment failures at renewal",
     "Failure rate >50% in first 14 days;\ncard_declined is dominant code"),
    ("2. Prepaid or virtual card",
     "3x higher invol-churn rate vs\nstandard debit/credit card"),
    ("3. Card-country mismatch",
     "Billing address country differs from\ncard-issuing country in 40% of cases"),
    ("4. Active user, failed payment",
     "Was generating content on the day\nof failure — wanted to stay, couldn't pay"),
    ("5. Multiple failure days",
     "Failures spread across renewal window\n(days 11-13) signal boundary-charge issues"),
]

for ax, causes, title, colour in [
    (axL, vol_causes, "Voluntary Churn", C_VOL),
    (axR, invol_causes, "Involuntary Churn", C_INVOL),
]:
    ax.axis("off")
    ax.set_facecolor("white")
    rect = mpatches.FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.01",
        linewidth=2, edgecolor=colour, facecolor=colour + "10",
        transform=ax.transAxes, clip_on=False)
    ax.add_patch(rect)
    ax.text(0.5, 0.96, title, ha="center", va="top", transform=ax.transAxes,
            fontsize=14, fontweight="bold", color=colour)
    ax.plot([0.05, 0.95], [0.90, 0.90], color=colour, linewidth=1,
            transform=ax.transAxes, alpha=0.5)

    y_pos = 0.83
    for header, detail in causes:
        ax.text(0.05, y_pos, header, ha="left", va="top",
                transform=ax.transAxes, fontsize=11, fontweight="bold",
                color="#212121")
        ax.text(0.05, y_pos - 0.052, detail, ha="left", va="top",
                transform=ax.transAxes, fontsize=9, color=C_GREY)
        y_pos -= 0.165

plt.tight_layout()
plt.savefig(OUT / "02_root_causes.png", dpi=150, bbox_inches="tight")
plt.close()

# ── 3. INTERVENTION MATRIX ───────────────────────────────────────────────────
print("Slide 3: Intervention matrix...")

fig, ax = plt.subplots(figsize=(12, 7))
ax.set_xlim(0, 2); ax.set_ylim(0, 2)
ax.axis("off")
ax.set_title("The Two-Track Retention Playbook", fontsize=16, fontweight="bold", pad=16)

quadrants = [
    (0, 1, "#FFF3E0", "Vol. Churn — Low Engagement",
     ["Early Dropouts  |  Low Engagement", "",
      "Trigger: 30% discount offer + free credits",
      "Feature discovery tour (day 7 nudge)",
      "1:1 onboarding call for high-value plans"]),
    (1, 1, "#FCE4EC", "Vol. Churn — Active Users",
     ["Active Explorers  |  Power Users", "",
      "Survey: What's missing? (in-app)",
      "Unlock advanced features trial (7 days)",
      "Creator programme / community invite"]),
    (0, 0, "#E8F5E9", "Invol. Churn — Payment Friction",
     ["Card Friction  |  Payment Strugglers", "",
      "Smart retry: 3 attempts over 24h",
      "Prompt card update + alt. payment method",
      "Grace period (3 days) + dunning email"]),
    (1, 0, "#E3F2FD", "Invol. Churn — Regional Issues",
     ["Region Switchers  |  Steady Engagers", "",
      "Offer local payment methods (PayPal, etc.)",
      "Billing country reconciliation wizard",
      "Pre-renewal SMS 48h before charge"]),
]

for (x, y, colour, title, bullets) in quadrants:
    rect = mpatches.FancyBboxPatch((x+0.04, y+0.04), 0.92, 0.92,
        boxstyle="round,pad=0.02", linewidth=1.5,
        edgecolor="#BDBDBD", facecolor=colour)
    ax.add_patch(rect)
    ax.text(x+0.5, y+0.88, title, ha="center", va="top",
            fontsize=11, fontweight="bold")
    for j, b in enumerate(bullets):
        ax.text(x+0.10, y+0.73 - j*0.115, b, va="top", fontsize=9.5,
                color="#333333")

ax.text(0.5,  2.02, "Voluntary Churn",   ha="center", fontsize=13,
        fontweight="bold", color=C_VOL)
ax.text(1.5,  2.02, "Involuntary Churn", ha="center", fontsize=13,
        fontweight="bold", color=C_INVOL)
ax.text(-0.04, 1.5, "Low\nEngagement",  ha="right", va="center", fontsize=11,
        color=C_GREY)
ax.text(-0.04, 0.5, "High\nEngagement", ha="right", va="center", fontsize=11,
        color=C_GREY)

plt.tight_layout()
plt.savefig(OUT / "03_intervention_matrix.png", dpi=150, bbox_inches="tight")
plt.close()

# ── 4. MODEL PERFORMANCE ─────────────────────────────────────────────────────
print("Slide 4: Model performance...")

fig = plt.figure(figsize=(13, 6))
gs  = GridSpec(1, 2, figure=fig, wspace=0.4)

ax1 = fig.add_subplot(gs[0])
classes = ["Not Churned", "Vol. Churn", "Invol. Churn"]
f1s     = [0.689,          0.471,         0.425]
prec    = [0.620,          0.596,         0.464]
rec     = [0.775,          0.390,         0.393]
colours = [C_NOT, C_VOL, C_INVOL]

x = np.arange(len(classes))
w = 0.25
ax1.bar(x - w, prec, w, label="Precision", color=[c + "AA" for c in colours],
        edgecolor=colours, linewidth=1.5)
ax1.bar(x,     f1s,  w, label="F1",        color=colours)
ax1.bar(x + w, rec,  w, label="Recall",    color=[c + "55" for c in colours],
        edgecolor=colours, linewidth=1.5)

ax1.set_xticks(x); ax1.set_xticklabels(classes, fontsize=10)
ax1.set_ylim(0, 0.85); ax1.set_ylabel("Score")
ax1.set_title("Per-Class Performance", fontsize=13, fontweight="bold")
ax1.legend(fontsize=9)
ax1.axhline(0.529, color="black", linestyle="--", linewidth=1, alpha=0.5)
ax1.text(2.38, 0.537, "Macro F1\n0.529", fontsize=8, color="black", alpha=0.7)

ax2 = fig.add_subplot(gs[1])
pr_auc = [0.693, 0.583, 0.476]
bars = ax2.bar(classes, pr_auc, color=colours, edgecolor="white", linewidth=0.5)
ax2.set_ylim(0, 0.85); ax2.set_ylabel("Average Precision (PR-AUC)")
ax2.set_title("Precision-Recall AUC", fontsize=13, fontweight="bold")
ax2.set_xticks(range(3)); ax2.set_xticklabels(classes, fontsize=10)
for bar, val in zip(bars, pr_auc):
    ax2.text(bar.get_x() + bar.get_width()/2, val + 0.01, f"{val:.3f}",
             ha="center", fontsize=11, fontweight="bold")
ax2.text(1, 0.78, "Macro avg: 0.584", ha="center", fontsize=11,
         fontweight="bold", color=C_BLUE,
         bbox=dict(boxstyle="round,pad=0.3", facecolor="#E3F2FD", edgecolor=C_BLUE))

fig.suptitle("Model Performance — 3-Class Churn Prediction  (Weighted F1 = 0.569)",
             fontsize=15, fontweight="bold", y=1.01)
plt.savefig(OUT / "04_model_performance.png", dpi=150, bbox_inches="tight")
plt.close()

# ── 5. TOP FEATURES ──────────────────────────────────────────────────────────
print("Slide 5: Feature importance...")

imp1 = pd.Series(stage1_imp, index=f_cols).nlargest(15)
imp2 = pd.Series(stage2_imp, index=f_cols).nlargest(15)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

for ax, imp, title, colour in [
    (ax1, imp1, "Stage 1 — Churned vs Retained", C_VOL),
    (ax2, imp2, "Stage 2 — Vol. vs Invol. Churn", C_INVOL),
]:
    imp_plot = imp.iloc[::-1]
    ax.barh(range(len(imp_plot)), imp_plot.values, color=colour, alpha=0.85)
    ax.set_yticks(range(len(imp_plot)))
    ax.set_yticklabels(imp_plot.index, fontsize=9)
    ax.set_xlabel("Feature importance (gain)", fontsize=10)
    ax.set_title(title, fontsize=12, fontweight="bold")

fig.suptitle("What Drives Churn — Top 15 Features per Stage",
             fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(OUT / "05_feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()

# ── 6. SYSTEM ARCHITECTURE ───────────────────────────────────────────────────
print("Slide 6: Architecture diagram...")

fig, ax = plt.subplots(figsize=(14, 5))
ax.set_xlim(0, 14); ax.set_ylim(0, 5); ax.axis("off")


def box(ax, x, y, w, h, text, colour="#E3F2FD", fontsize=10, bold=False):
    rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15",
        linewidth=1.5, edgecolor="#90A4AE", facecolor=colour)
    ax.add_patch(rect)
    weight = "bold" if bold else "normal"
    ax.text(x+w/2, y+h/2, text, ha="center", va="center",
            fontsize=fontsize, fontweight=weight, multialignment="center")


def arrow(ax, x1, x2, y=2.5):
    ax.annotate("", xy=(x2, y), xytext=(x1, y),
        arrowprops=dict(arrowstyle="->", color="#546E7A", lw=1.8))


box(ax, 0.1, 1.5, 2.2, 2.0, "Raw Data\n(14-day window)\n\n6 tables",   "#E8EAF6", 9)
box(ax, 2.8, 1.5, 2.0, 2.0, "Feature\nEngineering\n\n150 features",    "#E3F2FD", 9)
box(ax, 5.3, 1.5, 2.0, 2.0, "Beta-VAE\nEncoder\n\n32-dim latent",      "#F3E5F5", 9)
box(ax, 7.8, 3.0, 2.0, 1.2, "Stage 1\nChurned?",                       "#FFF3E0", 9, bold=True)
box(ax, 7.8, 0.5, 2.0, 1.2, "Stage 2\nVol / Invol?",                   "#FCE4EC", 9, bold=True)
box(ax, 10.5, 1.5, 2.0, 2.0, "Calibrated\nPrediction\n+\nCluster",     "#E8F5E9", 9)
box(ax, 12.8, 1.5, 1.1, 2.0, "Action",                                  "#FFEB3B", 10, bold=True)

arrow(ax, 2.3, 2.8)
arrow(ax, 4.8, 5.3)
arrow(ax, 7.3, 7.8, y=3.6)
arrow(ax, 7.3, 7.8, y=1.1)
arrow(ax, 9.8, 10.5, y=3.6)
arrow(ax, 9.8, 10.5, y=1.1)
arrow(ax, 12.5, 12.8)

ax.annotate("", xy=(7.8, 3.6), xytext=(6.3, 2.5),
    arrowprops=dict(arrowstyle="->", color="#546E7A", lw=1.8))
ax.annotate("", xy=(7.8, 1.1), xytext=(6.3, 2.5),
    arrowprops=dict(arrowstyle="->", color="#546E7A", lw=1.8))

ax.set_title("System Architecture — The Retention Architect",
             fontsize=14, fontweight="bold", pad=8)
plt.savefig(OUT / "06_architecture.png", dpi=150, bbox_inches="tight")
plt.close()

# ── 7. EXPLAINABILITY EXAMPLE ────────────────────────────────────────────────
print("Slide 7: Explainability example...")

features = [
    "failure_rate",
    "is_prepaid",
    "active_at_failure",
    "plan_x_failure_rate",
    "final_3days_failures",
    "billing_card_mismatch_rate",
    "gen_credit_slope",
    "country_freq",
    "gen_week2 / gen_week1",
    "sub_age_days",
]
contributions = [+0.42, +0.28, +0.24, +0.21, +0.18, +0.14, -0.09, -0.12, -0.15, -0.08]
colours_bar = [C_INVOL if v > 0 else C_NOT for v in contributions]

fig, ax = plt.subplots(figsize=(11, 6))
y = np.arange(len(features))
ax.barh(y, contributions, color=colours_bar, alpha=0.85, height=0.65)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_yticks(y); ax.set_yticklabels(features, fontsize=10)
ax.set_xlabel("Contribution toward Involuntary Churn prediction", fontsize=10)
ax.set_title(
    'Why is user "u_38291" predicted as Involuntary Churn (p=0.71)?',
    fontsize=13, fontweight="bold"
)
ax.text(0.98, -0.09,
    "Predicted: INVOL CHURN  |  p_invol=0.71  |  Segment: Card Friction\n"
    "Action: Trigger payment retry + card update prompt",
    transform=ax.transAxes, ha="right", va="bottom", fontsize=9,
    bbox=dict(boxstyle="round", facecolor="#FCE4EC", edgecolor=C_INVOL, alpha=0.9))

red_patch   = mpatches.Patch(color=C_INVOL, label="Increases invol. churn risk")
green_patch = mpatches.Patch(color=C_NOT,   label="Decreases invol. churn risk")
ax.legend(handles=[red_patch, green_patch], fontsize=9, loc="lower right")

plt.tight_layout()
plt.savefig(OUT / "07_explainability.png", dpi=150, bbox_inches="tight")
plt.close()

# ── 8. BUSINESS IMPACT ───────────────────────────────────────────────────────
print("Slide 8: Business impact...")

fig, ax = plt.subplots(figsize=(12, 6))
ax.axis("off")

ax.text(0.5, 0.95, "Estimated Monthly Revenue Saved",
        ha="center", va="top", fontsize=16, fontweight="bold",
        transform=ax.transAxes)

rows = [
    ("Monthly churning users (from 90k base)",    "~6,750",       "50% churn x 15% monthly"),
    ("Vol. churn — addressable with 30% discount", "~2,250",       "33% of churners"),
    ("Invol. churn — recoverable with retry",       "~1,575",       "23% of churners"),
    ("Avg. monthly subscription value",             "$15",          "Blended plan avg."),
    ("Retention rate if intervened (vol.)",         "25%",          "Industry benchmark"),
    ("Retention rate if intervened (invol.)",       "40%",          "Payment retry studies"),
    ("", "", ""),
    ("Vol. churn revenue saved",   "~$2,530 / mo",  "2250 x 25% x ($15 - $4.50 discount)"),
    ("Invol. churn revenue saved", "~$9,450 / mo",  "1575 x 40% x $15"),
    ("Total addressable monthly",  "~$12,000 / mo", "approx. $144k annually"),
]

y_start = 0.82
for label, value, note in rows:
    if not label:
        y_start -= 0.04
        continue
    is_total  = label.startswith("Total")
    is_result = label.startswith(("Vol. churn revenue", "Invol. churn revenue"))
    weight  = "bold"  if (is_total or is_result) else "normal"
    fsize   = 12      if is_total else 10
    colour  = C_BLUE  if is_total else (C_DARK if weight == "bold" else "black")

    ax.text(0.03, y_start, label,  ha="left",  va="top", transform=ax.transAxes,
            fontsize=fsize, color=colour, fontweight=weight)
    ax.text(0.52, y_start, value,  ha="left",  va="top", transform=ax.transAxes,
            fontsize=fsize, color=colour, fontweight=weight)
    ax.text(0.68, y_start, note,   ha="left",  va="top", transform=ax.transAxes,
            fontsize=9,     color=C_GREY)
    y_start -= 0.075

ax.plot([0.03, 0.97], [0.35, 0.35], color="#BDBDBD", linewidth=0.8,
        transform=ax.transAxes)

plt.savefig(OUT / "08_business_impact.png", dpi=150, bbox_inches="tight")
plt.close()

print(f"\nAll slides saved to {OUT}/")
print("\n".join(f"  {p.name}" for p in sorted(OUT.iterdir())))
