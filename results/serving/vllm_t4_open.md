## Setup
- `vllm_t4_open`: http://localhost:8000/v1, mode open, max_tokens 160, ignore_eos False, stop [], requests/level 128

## output tokens/s (all requests)

| req/s offered | vllm_t4_open |
|---|---|
| 1 | 48 |
| 2 | 99 |
| 4 | 191 |
| 8 | 367 |
| 16 | 671 |
| 32 | 892 |

## requests/s

| req/s offered | vllm_t4_open |
|---|---|
| 1 | 0.86 |
| 2 | 1.72 |
| 4 | 3.38 |
| 8 | 6.57 |
| 16 | 12.16 |
| 32 | 15.41 |

## TTFT p50 (s)

| req/s offered | vllm_t4_open |
|---|---|
| 1 | 0.061 |
| 2 | 0.066 |
| 4 | 0.066 |
| 8 | 0.074 |
| 16 | 0.091 |
| 32 | 0.986 |

## TTFT p95 (s)

| req/s offered | vllm_t4_open |
|---|---|
| 1 | 0.086 |
| 2 | 0.089 |
| 4 | 0.089 |
| 8 | 0.124 |
| 16 | 0.118 |
| 32 | 1.200 |

## TPOT p50 (s/token)

| req/s offered | vllm_t4_open |
|---|---|
| 1 | 0.0173 |
| 2 | 0.0170 |
| 4 | 0.0175 |
| 8 | 0.0190 |
| 16 | 0.0254 |
| 32 | 0.0398 |

## E2E p95 (s)

| req/s offered | vllm_t4_open |
|---|---|
| 1 | 1.71 |
| 2 | 1.74 |
| 4 | 1.84 |
| 8 | 1.87 |
| 16 | 2.53 |
| 32 | 4.83 |

## SLO met

| req/s offered | vllm_t4_open |
|---|---|
| 1 | 100% |
| 2 | 100% |
| 4 | 100% |
| 8 | 100% |
| 16 | 100% |
| 32 | 57% |

## mean output tokens

| req/s offered | vllm_t4_open |
|---|---|
| 1 | 56 |
| 2 | 58 |
| 4 | 57 |
| 8 | 56 |
| 16 | 55 |
| 32 | 58 |

## share at max_tokens

| req/s offered | vllm_t4_open |
|---|---|
| 1 | 0% |
| 2 | 0% |
| 4 | 1% |
| 8 | 0% |
| 16 | 0% |
| 32 | 0% |

## Checks
- `vllm_t4_open`: mean output tokens 55 to 58
