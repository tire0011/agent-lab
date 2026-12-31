# Free pre-review probe record for #1284 part 2 (#1314)

Read-only measurement over the production snapshot (`NEXUS_PROD_DB_SNAPSHOT`,
`mode=ro`), no model call, no write. Part 1 (`modules/prereview_probe_scheduler.py`)
replayed the stored pre-review prompt over 30 cases (15 review-blocked, 15
merged-clean) with three free models; `service_settings.prereview_probe_last`
shows every model `done` with 0 errors (finished 2026-12-31T14:14:23Z), so the
#1314 gate is met. Metrics are `modules.prereview_replay.summarize` over the
probe's JSONL rows; verdicts apply the #1170 rule
(`modules.prereview_replay.prereview_decision`: recall >= 0.50, false_alarm_share
<= 0.20, median latency < 60 s, >= 20 scored rows).

```sh
python scripts/report_1284_free_prereview.py --db "$NEXUS_PROD_DB_SNAPSHOT"
```

## Result (n = 30 per model, all scored, 0 errors)

| model | n | recall | false_alarm_share | median_latency_s | errors |
| --- | --- | --- | --- | --- | --- |
| codestral | 30 | 0.121 | 0.933 | 0.858 | 0 |
| gemini-3.5-flash-lite | 30 | 0.061 | 0.333 | 0.732 | 0 |
| mistral-small | 30 | 0.152 | 0.800 | 2.214 | 0 |

- codestral: fail (recall 0.121 < 0.5; false_alarm_share 0.933 > 0.2)
- gemini-3.5-flash-lite: fail (recall 0.061 < 0.5; false_alarm_share 0.333 > 0.2)
- mistral-small: fail (recall 0.152 < 0.5; false_alarm_share 0.8 > 0.2)
- Overall: no_free_model

`false_alarm_share`: share of the 15 clean cases whose answer claimed a
blocking problem instead of `NONE`; `recall`: matched paid findings over all
paid findings of the 15 blocked cases. Case ids: 0d293155cf1b4e3aa46470a683745463 c7ea3f5ddde14a54b3bc62e1da8de4fc 02735979ea994d67a2d6c0ce634b7ca7 537d2e977296435d8e1895e31fdea984
5a8462c9d13248cab0094c25b1c5f801 368897eef9e94bf4b7e4907729543bcd f77fea8e5ec5406cabbde1da1997e44c 4cf825a177274f9ba877149755ae4f78
ebabbf347531485b8e74d474642a1c44 2bdefdd335ae4331a6536a1a7643a167 dc1b9766e7014a60bbb357e23b1fd538 4f3a35ef3aba4c2fa60db61570478df4
6540e3e8882649cabcada148e2b8c19a 79596ddb4a4e4893b5ef340513cb52b8 44b5b502e810483bbd31734ab86fb56f a7207234ea9144a8aaaa0a50971f4250
9bcdf9e5ea1d457d81b44f6957288815 b1a6154fad914c9bb6b857bed708c28a f3f6ba45669647348735f0d205c67d92 b7c2720141294763b8989acadefd33cd
8684112682c34b9687e3c9fbdfa14381 a35d9ff230504e63a12a65186f0a482f 5206268a914d4aa59c4196cbaf92aaf4 010b8a1df8f44b81b19ea3a54fc76387
e570737617cc45fa8ec7b179ac022e06 4372f8ef2b7e44dfae7b14dc1829abd2 a30335a615d143ccb57a37d567ffd474 9c44a5019b8642049850673c64d76435
0d77b0aa3582423780809035e2c913a0 2788fa63b8e2480d8926288c50feaaa1

## Proposal (no free model passed)

Every free model fails the #1170 rule on recall (0.061-0.152 vs >= 0.50) and two
also on false alarms (0.800-0.933 vs <= 0.20); latency is the only passing
limit (0.732-2.214 s vs < 60 s), so the free tier is fast but cannot catch the
paid reviewer's blockers. Request to the owner: allow the paid Mistral 5 Nano
trial of #1284 (create the La Plateforme API key, add a reviewer entry and a
price row), then run it in shadow mode on the same 30 cases.

Cost estimate per review, from the stored `experiments.diff_text` sizes of the
30 probe cases at the #1284 prices ($0.105 input / $0.30 output per 1M tokens):
the mean diff (9034 B, ~2258 input tokens) plus the 1024-token answer cap
(`modules/home_gpu_batch_lane.DEFAULT_MAX_TOKENS`) is about **$0.00054 per
review** ($0.00024 input + $0.00031 output), the largest stored diff (18557 B)
about **$0.00079**; 100 reviews cost well under $0.10, dominated by key setup.
