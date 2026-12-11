# Data

The statements and party positions are **not** in this repository. They come from the
official dataset published by the Bundeszentrale für politische Bildung (bpb), which is
its author. The bpb forbids any use except analysis for scientific or journalistic
purposes and publishing the results, and explicitly forbids building tools in which
people compute their own closeness to parties.

To reproduce the analysis:

1. Download *Wahl-O-Mat Bundestagswahl 2025 – Datensatz* from the bpb:
   <https://www.bpb.de/themen/wahl-o-mat/bundestagswahl-2025/558463/download>
   (this analysis used version v1.02).
2. Unzip it and put the `.xlsx` file into this folder (`data/`). It is git-ignored.
3. `run.py` reads the statements and `score.py` the party positions from it
   (`partystance/bpb_data.py`).

Read the bpb's notice (`Hinweis.txt` in the download) before using the data.
