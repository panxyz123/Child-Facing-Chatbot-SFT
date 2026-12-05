## Setup
- `vllm_t4_fixed`: http://localhost:8000/v1, mode closed, max_tokens 160, ignore_eos True, stop [], requests/level 32
- `vllm_t4_fixed_hi`: http://localhost:8000/v1, mode closed, max_tokens 160, ignore_eos True, stop [], requests/level 128
- `vllm_t4_stop`: http://localhost:8000/v1, mode closed, max_tokens 160, ignore_eos False, stop [], requests/level 32
- `vllm_t4_stop_hi`: http://localhost:8000/v1, mode closed, max_tokens 160, ignore_eos False, stop [], requests/level 128

## output tokens/s (all requests)

| concurrency | vllm_t4_fixed | vllm_t4_fixed_hi | vllm_t4_stop | vllm_t4_stop_hi |
|---|---|---|---|---|
| 1 | 64 |  | 49 |  |
| 2 | 125 |  | 115 |  |
| 4 | 236 |  | 216 |  |
| 8 | 425 |  | 370 |  |
| 16 |  | 719 |  | 646 |
| 32 |  | 1029 |  | 854 |
| 64 |  | 1530 |  | 1210 |

## requests/s

| concurrency | vllm_t4_fixed | vllm_t4_fixed_hi | vllm_t4_stop | vllm_t4_stop_hi |
|---|---|---|---|---|
| 1 | 0.40 |  | 0.89 |  |
| 2 | 0.78 |  | 2.11 |  |
| 4 | 1.47 |  | 3.82 |  |
| 8 | 2.66 |  | 6.79 |  |
| 16 |  | 4.49 |  | 11.14 |
| 32 |  | 6.43 |  | 15.77 |
| 64 |  | 9.56 |  | 21.75 |

## TTFT p50 (s)

| concurrency | vllm_t4_fixed | vllm_t4_fixed_hi | vllm_t4_stop | vllm_t4_stop_hi |
|---|---|---|---|---|
| 1 | 0.044 |  | 0.052 |  |
| 2 | 0.061 |  | 0.057 |  |
| 4 | 0.069 |  | 0.062 |  |
| 8 | 0.127 |  | 0.076 |  |
| 16 |  | 0.202 |  | 0.083 |
| 32 |  | 0.400 |  | 0.211 |
| 64 |  | 0.587 |  | 0.372 |

## TTFT p95 (s)

| concurrency | vllm_t4_fixed | vllm_t4_fixed_hi | vllm_t4_stop | vllm_t4_stop_hi |
|---|---|---|---|---|
| 1 | 0.099 |  | 0.064 |  |
| 2 | 0.081 |  | 0.080 |  |
| 4 | 0.110 |  | 0.107 |  |
| 8 | 0.206 |  | 0.131 |  |
| 16 |  | 0.399 |  | 0.234 |
| 32 |  | 0.523 |  | 0.521 |
| 64 |  | 0.756 |  | 0.706 |

## TPOT p50 (s/token)

| concurrency | vllm_t4_fixed | vllm_t4_fixed_hi | vllm_t4_stop | vllm_t4_stop_hi |
|---|---|---|---|---|
| 1 | 0.0153 |  | 0.0197 |  |
| 2 | 0.0158 |  | 0.0161 |  |
| 4 | 0.0166 |  | 0.0169 |  |
| 8 | 0.0181 |  | 0.0184 |  |
| 16 |  | 0.0210 |  | 0.0213 |
| 32 |  | 0.0289 |  | 0.0291 |
| 64 |  | 0.0379 |  | 0.0373 |

## E2E p95 (s)

| concurrency | vllm_t4_fixed | vllm_t4_fixed_hi | vllm_t4_stop | vllm_t4_stop_hi |
|---|---|---|---|---|
| 1 | 2.58 |  | 1.87 |  |
| 2 | 2.63 |  | 1.55 |  |
| 4 | 2.81 |  | 1.73 |  |
| 8 | 3.11 |  | 1.67 |  |
| 16 |  | 3.75 |  | 2.31 |
| 32 |  | 5.07 |  | 3.06 |
| 64 |  | 6.80 |  | 4.16 |

## SLO met

| concurrency | vllm_t4_fixed | vllm_t4_fixed_hi | vllm_t4_stop | vllm_t4_stop_hi |
|---|---|---|---|---|
| 1 | 100% |  | 100% |  |
| 2 | 100% |  | 100% |  |
| 4 | 100% |  | 100% |  |
| 8 | 100% |  | 100% |  |
| 16 |  | 100% |  | 100% |
| 32 |  | 100% |  | 100% |
| 64 |  | 100% |  | 100% |

## mean output tokens

| concurrency | vllm_t4_fixed | vllm_t4_fixed_hi | vllm_t4_stop | vllm_t4_stop_hi |
|---|---|---|---|---|
| 1 | 160 |  | 56 |  |
| 2 | 160 |  | 55 |  |
| 4 | 160 |  | 57 |  |
| 8 | 160 |  | 55 |  |
| 16 |  | 160 |  | 58 |
| 32 |  | 160 |  | 54 |
| 64 |  | 160 |  | 56 |

## share at max_tokens

| concurrency | vllm_t4_fixed | vllm_t4_fixed_hi | vllm_t4_stop | vllm_t4_stop_hi |
|---|---|---|---|---|
| 1 | 100% |  | 0% |  |
| 2 | 100% |  | 0% |  |
| 4 | 100% |  | 0% |  |
| 8 | 100% |  | 0% |  |
| 16 |  | 100% |  | 1% |
| 32 |  | 100% |  | 0% |
| 64 |  | 100% |  | 0% |

## Checks
- `vllm_t4_fixed`: mean output tokens 160 to 160
- `vllm_t4_fixed_hi`: mean output tokens 160 to 160
- `vllm_t4_stop`: mean output tokens 55 to 57
- `vllm_t4_stop_hi`: mean output tokens 54 to 58
