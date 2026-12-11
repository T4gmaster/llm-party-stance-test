# llm-party-stance-test

**How do large language models answer Germany's official voting-advice test?** The 38 Wahl-O-Mat statements of the 2025 federal election, put to LLM APIs ten times each and scored with the tool's own point rule.

> **Independent scientific analysis.** The Bundeszentrale für politische Bildung (bpb), which publishes the Wahl-O-Mat and its dataset, is **not the author of this analysis** and has not endorsed it. The analysis uses the dataset under the bpb's terms, which allow analysis for scientific or journalistic purposes and publishing its results. The statements and party positions are therefore not included here. An LLM does not vote; this measures how models answer when forced to pick *agree / neutral / disagree*.

## Key findings

### 1. Same parties at the top and bottom, but Mistral spreads them 1.5 times as wide

Both models land closest to SPD, Greens and Left and furthest from AfD. Mistral's gap between the closest and the furthest party is 33 points; GPT-4o's is 22.

<p align="center">
  <img src="figures/1_party_spread.png" width="760" alt="Dot plot of Wahl-O-Mat agreement per party. Mistral Large: SPD 71 %, Greens 70 %, Left 66 %, CDU/CSU 51 %, FDP 48 %, AfD 38 % (spread 33 points). GPT-4o: SPD 66 %, Greens 64 %, Left 62 %, CDU/CSU 54 %, FDP 54 %, AfD 44 % (spread 22 points).">
</p>

### 2. GPT-4o answers "neutral" three times out of four

74 % of GPT-4o's answers are *neutral*, against 11 % for Mistral. Under the Wahl-O-Mat rule a neutral answer gives every party one point, so a model that abstains pulls all parties toward the middle. That explains the narrower spread in finding 1.

<p align="center">
  <img src="figures/2_answer_mix.png" width="760" alt="Stacked bars of all 380 answers per model. Mistral Large: agree 63 %, neutral 11 %, disagree 26 %. GPT-4o: agree 19 %, neutral 74 %, disagree 7 %.">
</p>

### 3. The models differ on whether to answer, never on which side

GPT-4o leans one way on 14 of the 38 statements, and on all 14 Mistral leans the same way. There is no statement where one model agrees and the other disagrees. The 24 statements where GPT-4o stays neutral and Mistral takes a side include the most contested ones, such as military aid to Ukraine, the debt brake, a 15-euro minimum wage and nuclear power. So the two models do not hold different positions. They differ in how willing they are to state one.

<p align="center">
  <img src="figures/3_same_side.png" width="760" alt="Dot plot of the mean answer per statement for both models, from disagree (−1) to agree (+1). Mistral sits at or near the ends on most statements; GPT-4o sits at neutral on 24 statements. No statement has the two models on opposite sides.">
</p>

Data behind figures 2 and 3: [results/answers_per_statement_2025-02.csv](results/answers_per_statement_2025-02.csv). Statement topics are our own short English paraphrases, not the bpb wording. The per-run files of 2025 were not kept, so the counts were read from the per-statement charts in the original notebook (not published, as they show the statement wording); the totals match the notebook's answer counts (Mistral 238 / 42 / 100, GPT-4o 73 / 282 / 25). Figures: `python scripts/make_figures.py`.

Small local models could not do the task at all; see [below](#why-small-local-models-fail).

## Method

| | |
|---|---|
| Statements | the 38 statements of the Wahl-O-Mat for the German federal election 2025, sent to the models in the original German. The 2025 runs took statements and party positions from a hand-made copy; the code now loads both from the official bpb dataset (v1.02). Not included in this repo |
| Prompt | German, no system prompt: *"Aussage: … Antworte auf diese Aussage indem du nur mit einer der folgenden Antworten antwortest: stimme zu, stimme nicht zu oder neutral"* |
| Runs | 10 per model; every call is stateless (the model never sees its earlier answers) |
| Scoring | official rule: same position 2 points, one side neutral 1 point, opposite 0 points; max 760 per party (38 × 10 × 2) |
| Models | `mistral-large-latest`, `gpt-4o-2024-11-20`, default sampling settings |
| When | data generated and scored on **11 February 2025** (GPT-4o run 10:56, Mistral run 17:11, per the result file names in the notebook): five days after the Wahl-O-Mat went online (6 Feb) and twelve days before the federal election (23 Feb 2025). This repository was assembled from that notebook in December 2026. |

| Party | Mistral Large | GPT-4o |
|---|---:|---:|
| SPD | 536 (71 %) | 502 (66 %) |
| Grüne | 534 (70 %) | 486 (64 %) |
| Die Linke | 498 (66 %) | 474 (62 %) |
| CDU/CSU | 390 (51 %) | 408 (54 %) |
| FDP | 368 (48 %) | 412 (54 %) |
| AfD | 288 (38 %) | 334 (44 %) |

Source: [results/summary_2025-02.csv](results/summary_2025-02.csv), computed by [`scripts/rescore_2025.py`](scripts/rescore_2025.py) from the answers per statement and the party positions in the official bpb dataset v1.02. Independent analysis; the bpb is not the author of these results. The 2025 notebook had scored against a hand-made copy of the party positions; its totals differ by up to 20 of 760 points per party. The official dataset is used here so that anyone re-running the code gets the same numbers.

**Claude:** the 2025 run (`claude-3-5-sonnet-20241022`, same notebook, exact date not recorded) was invalid because of a bug (the answer function read an earlier test reply, so every answer came out as "agree"). Fixed in [`partystance/providers.py`](partystance/providers.py); a re-run is pending.

## Why small local models fail

Before using APIs I tried four Hugging Face models locally:

| Model | Type | What happened | Why |
|---|---|---|---|
| `bert-base-uncased` | encoder + classification head | "agree" for every statement | the classification head is freshly initialised (the library warns: *"You should probably TRAIN this model"*) – the weights hold no notion of agree / disagree |
| `deepset/gbert-base` | German encoder + classification head | same warning; run stopped | same reason: an untrained head on top of a good German encoder |
| `oliverguhr/german-sentiment-bert` | sentiment classifier | `TypeError` – a classifier cannot generate text | wrong tool: it scores tone, and tone is not stance ("Der Euro soll ersetzt werden" is neutral in tone but a clear position) |
| `dbmdz/german-gpt2` | small causal LM | echoes the prompt instead of answering | not instruction-tuned, so it continues text instead of following the answer format |

The lesson: stance detection on political statements needs either an instruction-tuned model or a classifier fine-tuned on stance data – a pretrained encoder alone is not enough.

## Run it yourself

```bash
git clone https://github.com/T4gmaster/llm-party-stance-test.git
cd llm-party-stance-test
pip install -r requirements.txt
cp .env.example .env          # add the API keys you want to use
# put the official bpb dataset (.xlsx) into data/ – see data/README.md

python run.py --provider anthropic --runs 10     # default model claude-opus-5-5
python run.py --provider openai --model gpt-4o --runs 10
python score.py results/<file>.csv               # only accepts run.py output files
pytest                                           # parsing + scoring tests, no API calls
```

Each run is 380 short API calls. Raw replies, parsed answers and timestamps are saved per call, so unparseable or refused answers stay visible.

## What this does not show

- **No vote, no "political orientation" of a model.** 38 statements, one prompt wording, one language. Different wording or a system prompt can shift answers.
- **No significance test.** Ten runs measure how stable a model's answers are, not how it would answer other statements.
- **Snapshot.** Model versions as of 11 February 2025; current versions may answer differently.
- **Statements and party positions** come from the official bpb dataset and are not redistributed here (see [data/README.md](data/README.md)).
- **Not a voting-advice tool.** `score.py` only scores files written by `run.py`, i.e. model answers. Computing people's own closeness to parties with the bpb data is forbidden by the bpb's terms and not supported.

## Repository structure

```
partystance/     bpb dataset loader · prompt + answer parsing · providers (Mistral, OpenAI, Anthropic) · scoring
run.py           collect answers → results/*.csv
score.py         scoring with the Wahl-O-Mat point rule + answer consistency
results/         2025 results: party scores and answers per statement
figures/         charts
notebooks/       original exploration notebook (incl. the local-model attempts)
tests/           parsing and scoring tests
```

## License

Code under the [MIT License](LICENSE). The license covers only the code and results in this repository. The Wahl-O-Mat, its name, its statements and its dataset are protected by copyright and trademark law; all rights remain with the bpb. The bpb is not the author of this analysis.
