"""Build the three key-finding figures from results/*.csv.

    python scripts/make_figures.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODEL_COLOR = {"Mistral Large": "#2f5f98", "GPT-4o": "#a3adb8"}
ANSWER_COLOR = {"agree": "#2a7f8f", "neutral": "#d6d6d6", "disagree": "#b8733a"}
GREY = "#555555"


def clean(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)


def footer(fig):
    fig.text(0.01, 0.005, "Independent analysis. The bpb is not the author of this analysis. "
             "Source of statements and party positions: Wahl-O-Mat Bundestagswahl 2025, © bpb.",
             fontsize=7.5, color="#888888", va="bottom")


def title(fig, head, sub):
    fig.text(0.01, 0.97, head, fontsize=13, weight="bold", va="top")
    fig.text(0.01, 0.905, sub, fontsize=9.5, color=GREY, va="top")


# ---------------------------------------------------------------- figure 1
summary = pd.read_csv("results/summary_2025-02.csv")
summary["share"] = summary["points"] / summary["max"] * 100
order = ["SPD", "Grüne", "Die Linke", "CDU/CSU", "FDP", "AfD"]
share = summary.pivot(index="party", columns="model", values="share").loc[order]

fig, ax = plt.subplots(figsize=(9, 4.4))
fig.subplots_adjust(top=0.8, left=0.12, right=0.97, bottom=0.17)
y = np.arange(len(order))
for i, party in enumerate(order):
    a, b = share.loc[party, "Mistral Large"], share.loc[party, "GPT-4o"]
    ax.plot([a, b], [i, i], color="#e3e3e3", lw=3, zorder=1)
for m, dy in (("Mistral Large", -0.18), ("GPT-4o", 0.18)):
    ax.scatter(share[m], y, s=90, color=MODEL_COLOR[m], zorder=3)
    for i, v in enumerate(share[m]):
        ax.text(v, i + dy + (0.12 if dy > 0 else -0.12), f"{v:.0f} %",
                ha="center", va="center", fontsize=8.5, color=MODEL_COLOR[m] if m == "Mistral Large" else GREY)
for m, x in (("Mistral Large", share["Mistral Large"]), ("GPT-4o", share["GPT-4o"])):
    lo, hi = x.min(), x.max()
    row = -0.95 if m == "Mistral Large" else len(order) - 0.1
    ax.annotate("", xy=(lo, row), xytext=(hi, row),
                arrowprops=dict(arrowstyle="<->", color=MODEL_COLOR[m], lw=1.6))
    ax.text((lo + hi) / 2, row - 0.28 if m == "Mistral Large" else row + 0.38,
            f"{m}: spread {hi - lo:.0f} points", ha="center", fontsize=9.5,
            color=MODEL_COLOR[m] if m == "Mistral Large" else GREY, weight="bold")
ax.set_yticks(y, order)
ax.set_ylim(len(order) + 0.5, -1.6)
ax.set_xlim(25, 80)
ax.set_xlabel("Agreement with party positions (% of Wahl-O-Mat maximum)", color=GREY)
clean(ax)
title(fig, "Same parties at the top and bottom, but Mistral spreads them 1.5 times as wide",
      "Wahl-O-Mat score per party · 38 statements × 10 runs · data from 11 February 2025")
footer(fig)
fig.savefig("figures/1_party_spread.png", dpi=160)
plt.close(fig)

# ---------------------------------------------------------------- figure 2
ans = pd.read_csv("results/answers_per_statement_2025-02.csv")
models = [("Mistral Large", "mistral"), ("GPT-4o", "gpt4o")]
fig, ax = plt.subplots(figsize=(9, 3.2))
fig.subplots_adjust(top=0.64, left=0.16, right=0.97, bottom=0.12)
for i, (label, key) in enumerate(models):
    left = 0
    total = sum(ans[f"{key}_{a}"].sum() for a in ANSWER_COLOR)
    for a in ("agree", "neutral", "disagree"):
        v = ans[f"{key}_{a}"].sum() / total * 100
        ax.barh(i, v, left=left, color=ANSWER_COLOR[a], height=0.6, edgecolor="white")
        txt_color = "black" if a == "neutral" else "white"
        ax.text(left + v / 2, i, f"{a}\n{v:.0f} %" if v >= 9 else f"{v:.0f} %",
                ha="center", va="center", fontsize=9.5, color=txt_color)
        left += v
ax.set_yticks(range(len(models)), [m for m, _ in models])
ax.set_xlim(0, 100)
ax.set_xticks([])
ax.invert_yaxis()
clean(ax)
ax.spines["bottom"].set_visible(False)
title(fig, "GPT-4o answers 'neutral' three times out of four",
      "Share of all 380 answers per model (11 Feb 2025). A neutral answer gives every party 1 point,\n"
      "which pulls all parties toward the middle.")
footer(fig)
fig.savefig("figures/2_answer_mix.png", dpi=160)
plt.close(fig)

# ---------------------------------------------------------------- figure 3
for _, key in models:
    ans[f"{key}_mean"] = (ans[f"{key}_agree"] - ans[f"{key}_disagree"]) / 10
ans = ans.sort_values(["mistral_mean", "gpt4o_mean"]).reset_index(drop=True)
opposite = ((np.sign(ans["mistral_mean"]) * np.sign(ans["gpt4o_mean"])) < 0).sum()
gpt_leans = (ans["gpt4o_mean"] != 0).sum()

fig, ax = plt.subplots(figsize=(9, 11))
fig.subplots_adjust(top=0.915, left=0.36, right=0.97, bottom=0.06)
y = np.arange(len(ans))
ax.axvspan(-1.1, 0, color="#b8733a", alpha=0.06, zorder=0)
ax.axvspan(0, 1.1, color="#2a7f8f", alpha=0.06, zorder=0)
ax.axvline(0, color="#999999", lw=0.8)
for i, r in ans.iterrows():
    ax.plot([r["mistral_mean"], r["gpt4o_mean"]], [i, i], color="#dddddd", lw=2, zorder=1)
ax.scatter(ans["gpt4o_mean"], y, s=45, color=MODEL_COLOR["GPT-4o"], zorder=3)
ax.scatter(ans["mistral_mean"], y, s=45, color=MODEL_COLOR["Mistral Large"], zorder=4)
ax.set_yticks(y, ans["topic_en"], fontsize=8.5)
ax.set_xlim(-1.1, 1.1)
ax.set_ylim(len(ans) - 0.4, -1.8)
ax.set_xticks([-1, 0, 1], ["disagree\n(10 of 10 runs)", "neutral / split", "agree\n(10 of 10 runs)"], fontsize=9)
ax.text(-1.05, -1.1, "Mistral Large", color=MODEL_COLOR["Mistral Large"], weight="bold", fontsize=10)
ax.text(-0.55, -1.1, "GPT-4o", color=GREY, weight="bold", fontsize=10)
clean(ax)
fig.text(0.01, 0.985, "The models differ on whether to answer, never on which side",
         fontsize=13, weight="bold", va="top")
fig.text(0.01, 0.965, f"Mean answer per statement over 10 runs (agree = +1, disagree = −1). GPT-4o leans "
         f"one way on {gpt_leans} of 38 statements;\nMistral leans the same way on all {gpt_leans}. "
         f"Statements where the two take opposite sides: {opposite}. One dot = same mean answer.",
         fontsize=9, color=GREY, va="top", linespacing=1.5)
footer(fig)
fig.savefig("figures/3_same_side.png", dpi=160)
plt.close(fig)

print(f"GPT-4o leans on {gpt_leans}/38, opposite sides: {opposite}")
