# Local pre-review replay for #1076

On 2026-12-19 the read-only snapshot dry run selected 10 blocked and 10
clean experiments. A separate diff check with `scripts/local_prereview_replay.py`
and its rebuild_diff function reconstructed all 20 diffs. Zero were skipped.

The home-GPU lane stopped before inference because the mailbox was unconfigured.
No isolated VM model was available in the checkout. With zero answers, recall,
false-alarm share, throughput, model time and missed findings are unknown.

Defer wiring until at least eight cases are answered and both rates can be
computed. Open the wiring issue if recall reaches 30% and false alarms stay
at or below 20%. If the probe misses either threshold, try reviewing each
file separately to reduce truncation of later files.

Use the same snapshot and output file across restarts. The report sums elapsed
seconds for successful calls, including resumed answers. Missing legacy timing
makes the total unknown.

```sh
python scripts/local_prereview_replay.py --limit 10 --db "$NEXUS_PROD_DB_SNAPSHOT" --via home-gpu --out state/prereview_replay/2026-12-19.jsonl
```
