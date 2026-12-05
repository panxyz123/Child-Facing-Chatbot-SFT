## Setup
- `vllm_t4_prefix_off`: http://localhost:8000/v1, mode closed, max_tokens 32, ignore_eos False, stop [], requests/level 32
- `vllm_t4_prefix_on`: http://localhost:8000/v1, mode closed, max_tokens 32, ignore_eos False, stop [], requests/level 32

## output tokens/s (all requests)

| concurrency | vllm_t4_prefix_off | vllm_t4_prefix_on |
|---|---|---|
| 1 | 36 | 51 |

## requests/s

| concurrency | vllm_t4_prefix_off | vllm_t4_prefix_on |
|---|---|---|
| 1 | 1.17 | 1.66 |

## TTFT p50 (s)

| concurrency | vllm_t4_prefix_off | vllm_t4_prefix_on |
|---|---|---|
| 1 | 0.368 | 0.072 |

## TTFT p95 (s)

| concurrency | vllm_t4_prefix_off | vllm_t4_prefix_on |
|---|---|---|
| 1 | 0.380 | 0.079 |

## TPOT p50 (s/token)

| concurrency | vllm_t4_prefix_off | vllm_t4_prefix_on |
|---|---|---|
| 1 | 0.0165 | 0.0178 |

## E2E p95 (s)

| concurrency | vllm_t4_prefix_off | vllm_t4_prefix_on |
|---|---|---|
| 1 | 0.89 | 0.65 |

## SLO met

| concurrency | vllm_t4_prefix_off | vllm_t4_prefix_on |
|---|---|---|
| 1 | 100% | 100% |

## mean output tokens

| concurrency | vllm_t4_prefix_off | vllm_t4_prefix_on |
|---|---|---|
| 1 | 31 | 31 |

## share at max_tokens

| concurrency | vllm_t4_prefix_off | vllm_t4_prefix_on |
|---|---|---|
| 1 | 88% | 88% |

## Throughput relative to `vllm_t4_prefix_off` (output tokens/s)

| level | vllm_t4_prefix_on |
|---|---|
| 1 | 1.4x |

## Checks
- `vllm_t4_prefix_off`: up to 88% of answers hit max_tokens: answers are cut, check stop strings and sampling (e.g. repetition penalty) against the other servers
- `vllm_t4_prefix_off`: mean output tokens 31 to 31
- `vllm_t4_prefix_on`: up to 88% of answers hit max_tokens: answers are cut, check stop strings and sampling (e.g. repetition penalty) against the other servers
- `vllm_t4_prefix_on`: mean output tokens 31 to 31
