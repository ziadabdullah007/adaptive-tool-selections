# Held-out comparison

| Split | Agent | Success | Standard return | Cost | Time | Steps | Invalid actions per episode | Failure/incomplete |
|---|---|---|---|---|---|---|---|---|
| test | learned | 0.993 +/- 0.004 | 111.233 +/- 1.789 | 0.875 +/- 0.037 | 1.607 +/- 0.069 | 3.619 +/- 0.102 | 0.163 +/- 0.017 | 0.955 +/- 0.114 |
| test | random | 0.394 +/- 0.028 | -12.206 +/- 2.229 | 1.232 +/- 0.090 | 2.257 +/- 0.166 | 5.169 +/- 0.357 | 0.271 +/- 0.048 | 2.201 +/- 0.221 |
| test | rule_based | 0.630 +/- 0.000 | -23.672 +/- 0.278 | 2.402 +/- 0.007 | 4.022 +/- 0.012 | 8.719 +/- 0.020 | 0.000 +/- 0.000 | 7.459 +/- 0.020 |
| test | cost_unaware | 0.971 +/- 0.011 | 109.572 +/- 4.539 | 0.980 +/- 0.056 | 1.756 +/- 0.094 | 3.511 +/- 0.154 | 0.000 +/- 0.000 | 1.109 +/- 0.204 |
| train | learned | 0.998 +/- 0.002 | 120.508 +/- 0.991 | 0.664 +/- 0.018 | 1.180 +/- 0.035 | 3.126 +/- 0.052 | 0.000 +/- 0.000 | 0.630 +/- 0.056 |
| train | random | 0.403 +/- 0.024 | -9.302 +/- 1.922 | 1.218 +/- 0.102 | 2.232 +/- 0.187 | 5.099 +/- 0.383 | 0.261 +/- 0.036 | 2.129 +/- 0.238 |
| train | rule_based | 0.900 +/- 0.000 | 88.581 +/- 0.312 | 1.017 +/- 0.009 | 1.730 +/- 0.015 | 4.448 +/- 0.024 | 0.000 +/- 0.000 | 2.148 +/- 0.024 |
| train | cost_unaware | 0.990 +/- 0.009 | 121.309 +/- 3.201 | 0.650 +/- 0.049 | 1.156 +/- 0.083 | 2.953 +/- 0.139 | 0.000 +/- 0.000 | 0.473 +/- 0.157 |

## Robustness / adaptivity

| Scenario | Learned lookup tool |
|---|---|
| default | retriever |
| unreliable_retriever | web_search |
| expensive_web_search | web_search |

Lookup choices rank only the two lookup-capable tools (`retriever` and `web_search`);
the query is the shared-lookup fixture `capital of Egypt`.