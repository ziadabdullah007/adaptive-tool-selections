# Held-out comparison

| Split | Agent | Success | Standard return | Cost | Time | Steps | Invalid actions per episode | Failure/incomplete |
|---|---|---|---|---|---|---|---|---|
| test | learned | 1.000 +/- 0.000 | 112.539 +/- 2.200 | 0.863 +/- 0.057 | 1.597 +/- 0.106 | 2.986 +/- 0.137 | 0.042 +/- 0.034 | 0.420 +/- 0.145 |
| test | random | 0.393 +/- 0.027 | -25.449 +/- 2.971 | 1.232 +/- 0.090 | 2.257 +/- 0.166 | 5.169 +/- 0.357 | 0.271 +/- 0.048 | 2.201 +/- 0.221 |
| test | rule_based | 0.630 +/- 0.000 | -48.924 +/- 0.349 | 2.402 +/- 0.007 | 4.022 +/- 0.012 | 8.719 +/- 0.020 | 0.000 +/- 0.000 | 7.459 +/- 0.020 |
| test | cost_unaware | 0.971 +/- 0.011 | 99.096 +/- 5.103 | 0.980 +/- 0.056 | 1.756 +/- 0.094 | 3.511 +/- 0.154 | 0.000 +/- 0.000 | 1.109 +/- 0.204 |
| train | learned | 1.000 +/- 0.000 | 114.721 +/- 0.755 | 0.815 +/- 0.019 | 1.504 +/- 0.035 | 2.887 +/- 0.053 | 0.000 +/- 0.000 | 0.331 +/- 0.042 |
| train | random | 0.402 +/- 0.023 | -22.392 +/- 2.664 | 1.218 +/- 0.102 | 2.232 +/- 0.187 | 5.099 +/- 0.383 | 0.261 +/- 0.036 | 2.129 +/- 0.238 |
| train | rule_based | 0.900 +/- 0.000 | 77.849 +/- 0.402 | 1.017 +/- 0.009 | 1.730 +/- 0.015 | 4.448 +/- 0.024 | 0.000 +/- 0.000 | 2.148 +/- 0.024 |
| train | cost_unaware | 0.990 +/- 0.009 | 114.371 +/- 3.713 | 0.650 +/- 0.049 | 1.156 +/- 0.083 | 2.953 +/- 0.139 | 0.000 +/- 0.000 | 0.473 +/- 0.157 |

## Training coverage
Visited states: 84 / 84 stored (1.000); visited state-action pairs: 233 (0.347 of stored state-action pairs).

## Test success by category

| Agent | Calculation | Information retrieval | Structured query | Multi-step |
|---|---:|---:|---:|---:|
| learned | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1.000 +/- 0.000 | 1.000 +/- 0.000 |
| random | 0.504 +/- 0.091 | 0.492 +/- 0.047 | 0.504 +/- 0.050 | 0.072 +/- 0.020 |
| rule_based | 1.000 +/- 0.000 | 0.520 +/- 0.000 | 1.000 +/- 0.000 | 0.000 +/- 0.000 |
| cost_unaware | 1.000 +/- 0.000 | 0.964 +/- 0.020 | 1.000 +/- 0.000 | 0.920 +/- 0.061 |

## Robustness / adaptivity

| Scenario | Lookup attempt | Failed lookup tool history | Q retriever | Q web_search | Choice |
|---|---|---|---:|---:|---|
| default | first attempt | none | 63.000 | 51.900 | retriever |
| default | after retriever failures | retriever failed twice | 53.024 | 91.381 | web_search |
| unreliable_retriever | first attempt | none | 47.900 | 92.500 | web_search |
| unreliable_retriever | after retriever failures | retriever failed twice | 22.246 | 69.026 | web_search |
| expensive_web_search | first attempt | none | 19.900 | -18.600 | retriever |
| expensive_web_search | after retriever failures | retriever failed twice | -35.228 | -27.929 | web_search |

First-attempt Q-values show the policy's choice before observing lookup failures.
The follow-up rows are conditioned on two retriever failures in the current subtask.
The reported choice is the higher-Q lookup tool (retriever or web_search).