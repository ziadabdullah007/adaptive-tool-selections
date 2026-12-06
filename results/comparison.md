# Held-out comparison

| Split | Agent | Success | Standard return | Cost | Time | Steps | Invalid actions per episode | Failure/incomplete |
|---|---|---|---|---|---|---|---|---|
| test | learned | 0.630 +/- 0.000 | -27.049 +/- 0.479 | 1.599 +/- 0.013 | 2.785 +/- 0.025 | 8.366 +/- 0.029 | 0.000 +/- 0.000 | 3.760 +/- 0.020 |
| test | random | 0.393 +/- 0.027 | -25.449 +/- 2.971 | 1.232 +/- 0.090 | 2.257 +/- 0.166 | 5.169 +/- 0.357 | 0.271 +/- 0.048 | 2.201 +/- 0.221 |
| test | rule_based | 0.630 +/- 0.000 | -48.924 +/- 0.349 | 2.402 +/- 0.007 | 4.022 +/- 0.012 | 8.719 +/- 0.020 | 0.000 +/- 0.000 | 7.459 +/- 0.020 |
| test | cost_unaware | 0.971 +/- 0.011 | 99.096 +/- 5.103 | 0.980 +/- 0.056 | 1.756 +/- 0.094 | 3.511 +/- 0.154 | 0.000 +/- 0.000 | 1.109 +/- 0.204 |
| train | learned | 0.998 +/- 0.002 | 116.329 +/- 1.325 | 0.585 +/- 0.015 | 1.039 +/- 0.027 | 2.983 +/- 0.082 | 0.092 +/- 0.082 | 0.327 +/- 0.023 |
| train | random | 0.402 +/- 0.023 | -22.392 +/- 2.664 | 1.218 +/- 0.102 | 2.232 +/- 0.187 | 5.099 +/- 0.383 | 0.261 +/- 0.036 | 2.129 +/- 0.238 |
| train | rule_based | 0.900 +/- 0.000 | 77.849 +/- 0.402 | 1.017 +/- 0.009 | 1.730 +/- 0.015 | 4.448 +/- 0.024 | 0.000 +/- 0.000 | 2.148 +/- 0.024 |
| train | cost_unaware | 0.990 +/- 0.009 | 114.371 +/- 3.713 | 0.650 +/- 0.049 | 1.156 +/- 0.083 | 2.953 +/- 0.139 | 0.000 +/- 0.000 | 0.473 +/- 0.157 |

## Robustness / adaptivity

| Scenario | Query-length bucket | Q retriever | Q web_search | Choice |
|---|---|---:|---:|---|
| default | short | 44.879 | 51.353 | web_search |
| default | long | 95.181 | 71.188 | retriever |
| unreliable_retriever | short | 36.687 | 75.727 | web_search |
| unreliable_retriever | long | 47.670 | 68.427 | web_search |
| expensive_web_search | short | -28.616 | -47.052 | retriever |
| expensive_web_search | long | 100.027 | 12.452 | retriever |

Values are Q-values for generic short/long word-count buckets; query contents are not encoded.
The reported choice is the higher-Q lookup tool (retriever or web_search).