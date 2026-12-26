# Qwen VM comparison, 2026-12-26

Run `bash scripts/model-benchmark.sh --qwen-ab` from the checkout with both
Q4_K_M files installed. Each isolated llama-server uses two threads, one slot
and 8192 context tokens. Generation speed uses five fixed prompts, seed 42,
temperature zero and a 64-token cap. Quality uses the four controller scenarios.

| Source ID | Output tokens/s | Passed |
| --- | ---: | ---: |
| qwen-ab-1285-7mp59bqz-baseline-qwen2.5-coder-7b | 2.802 | 2/4 |
| qwen-ab-1285-hm30uyv2-qwen3.5-4b | 3.999 | 2/4 |

Both passed 288-after-briefing and question. The candidate was 43% faster.
The VM rejected the joined template option, so the candidate was measured
separately with the JSON argument split out and thinking disabled. These
observations are exploratory. Keep the current default. Only a complete
paired run writes summary.json under state/model-benchmark or OUT_DIR.
Eligibility requires higher throughput and no pass-rate drop. No automatic
switch occurs.
