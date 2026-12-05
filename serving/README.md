# Serving

How fast does a child get an answer, how many children can one machine serve, and which serving stack gets there?
Every number here uses the production model (Qwen2.5-1.5B-Instruct + the Sprout LoRA, merged) and the agent's own
prompts (retrieved passages included), unless marked otherwise.

## Highlights

- **vLLM on one T4: 2.4x faster decode and 2.5x throughput than HF `generate`** at the same batch size (15 ms vs
  37 ms per token for one user; 1,029 vs 414 tokens/s at 32).
- **64 concurrent users within the latency target on one T4** (TTFT p95 0.71 s, 21.8 requests/s); under Poisson
  arrivals, 16 requests/s are served with every request inside the SLO.
- **Prefix caching cuts time-to-first-token 5.1x** (368 to 72 ms) when requests share a ~1k-token block of
  retrieved facts.
- **The whole agent on a laptop answers in 8.3 s (p50) for one child**; generation is about 80% of it, and all the
  safety layers together add under 0.8 s.
- **Long-term memory costs no measurable latency**: extraction runs in the background after the answer.

SLO used everywhere: TTFT <= 1 s, TPOT <= 0.1 s per token, end to end <= 10 s; a request counts only if it meets
all three. Load generator: `scripts/bench_openai.py` (closed loop: N users, each sends again when answered; open
loop: Poisson arrivals at a fixed rate, so queues build up as they would with real traffic).

## The production model on a T4 (`serving/load_test_cloud.ipynb`, vLLM 0.34.0)

**vLLM vs HF `generate`**, same prompts, every answer forced to 160 tokens (`hf_t4.json`, `vllm_t4_fixed*.json`):

| batch / users | HF tokens/s | vLLM tokens/s | throughput | HF ms/step | vLLM TPOT | decode |
|---|---|---|---|---|---|---|
| 1 | 27 | 64 | 2.4x | 37.0 | 15.3 | 2.4x |
| 8 | 167 | 425 | 2.6x | 45.7 | 18.1 | 2.5x |
| 32 | 414 | 1,029 | 2.5x | 66.5 | 28.9 | 2.3x |

**Capacity, natural answer lengths** (mean 56 tokens; `vllm_t4_stop*.json`, closed loop):

| users | 1 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|
| requests/s | 0.9 | 3.8 | 6.8 | 11.1 | 15.8 | 21.8 |
| TTFT p95 | 0.06 s | 0.11 s | 0.13 s | 0.23 s | 0.52 s | 0.71 s |
| TPOT p50 | 20 ms | 17 ms | 18 ms | 21 ms | 29 ms | 37 ms |
| requests in SLO | 100% | 100% | 100% | 100% | 100% | 100% |

**Goodput, Poisson arrivals** (`vllm_t4_open.json`): 100% of requests meet the SLO up to 16 requests/s offered
(TTFT p95 0.12 s); at 32 requests/s queueing pushes TTFT p95 to 1.2 s and only 57% meet it. One T4 therefore
serves about 16 child requests per second.

**Prefix caching** (`vllm_t4_prefix_*.json`): 30 questions, each with the same ~1k-token block of retrieved facts,
one user. TTFT p50 368 ms with caching off, 72 ms on (5.1x). This is an upper bound for the agent: real requests
share only the short system prompt unless they retrieve the same passages.

## Local stacks on a laptop (Qwen, MacBook Air, Metal)

Natural lengths, 24 requests per level (`qwen_*_stop.json`; fixed-length runs in `qwen_*_fixed.json`):

| | llama.cpp `llama-server` | Ollama (GGUF import) | vllm-metal |
|---|---|---|---|
| TPOT p50, 1 user | 37 ms | 36 ms | 48 ms |
| requests in SLO, 4 users | 54% | 63% | **100%** |
| tokens/s, 8 users | **122** | 106 | 76 |
| requests in SLO, 8 users | 100% | 100% | 96% |

- **The agent uses llama.cpp**: lowest single-user latency (a family rarely has more than one or two children
  asking at once), the highest throughput at 8 users, and one GGUF file per model for both the generator and the
  guard.
- **Ollama's backend depends on the import format**: imported from safetensors it uses the MLX runner and serves
  one request at a time (with TinyLlama: 37 tokens/s at 8 users against 262 for llama.cpp, TTFT p95 15.7 s;
  ollama/ollama#17280); imported from GGUF it uses the llama.cpp runner and batches.
- **llama-server slows down at 2 to 4 users** (TPOT 70 to 110 ms, above the SLO) and recovers at 8. Its engine is
  not the cause: `llama-batched-bench` scales cleanly (28.5, 48, 108, 186 tokens/s at 1, 2, 4, 8 sequences;
  `batched_bench_qwen.txt`), so the slowdown is in the server's scheduling. vllm-metal is the steadiest stack in
  that range.

## The whole agent on a laptop (`scripts/bench_agent.py`)

Everything on one MacBook Air: input rules, router and input guard model in parallel, retrieval (embedding,
LanceDB with an IVF-PQ index, cross-encoder rerank), generation (llama.cpp), output rules and guard model. 20
requests per level, closed loop. The answer is returned only after the output guard has checked it (no streaming).

Test-split questions in their real mix (half knowledge questions, half chat, stories and narratives; the router sent
55% to retrieval), without and with long-term memory (5 children):

| users | end to end p50 / p95 | with memory | generation p50 | retrieval p50 | router + input guard p50 | output guard p50 |
|---|---|---|---|---|---|---|
| 1 | 8.3 s / 17.6 s | 7.6 s / 14.6 s | 6.9 s | 0.84 s | 0.38 s | 0.48 s |
| 2 | 13.1 s / 24.6 s | 10.7 s / 22.6 s | 10.7 s | 0.61 s | 0.90 s | 1.00 s |
| 4 | 15.9 s / 41.7 s | 12.1 s / 23.8 s | 10.1 s | 2.71 s | 1.14 s | 1.41 s |

Knowledge questions only (all retrieved): 8.7 s p50 for one user (`agent_mac_air.json`), 8.9 s with memory.

- **Generation dominates** (about 80% for one user). The input guard runs alongside the router and adds almost
  nothing; the output guard adds about 0.4 s.
- **Memory has no measurable cost**: p50 is level or lower with memory in both question sets, within the noise of
  20 requests per level. Its background extraction shares the generator, which can lengthen the tail.
- **The laptop does not scale with users**: from 1 to 4 users throughput rises only 1.6x to 2.5x while latency
  roughly doubles, because the two models, embedding and reranking share one memory bus. A family is served; more
  users need the GPU setup above.
- The vector index matters under load: before IVF-PQ, retrieval alone took 4 to 5 s with both model servers
  running; vector search itself fell from 667 ms to 30 ms at 0.975 recall@20 (`rag/README.md`).

## Limitations

- **No streaming, by design**: a child sees the answer only after the output guard has passed it, because text
  that appears and is then withdrawn is not acceptable for children. The cost is 8 s of waiting on a laptop;
  a "thinking" animation or sentence-by-sentence release with per-sentence rules are the options (future work).
- Small samples on the laptop (20 to 24 requests per level), one run each, on a fanless machine that throttles
  under sustained load; differences under about 20% are noise.
- Ollama's runs are not perfectly aligned with the others (it takes sampling settings from its Modelfile and
  ignores `ignore_eos`); the natural-length comparison above is the fair one.
- The cloud agent end to end was not run: on a T4 generation would take about 1 s for an average answer (56
  tokens at 15 to 20 ms), which would make CPU retrieval the main cost; this is an estimate from the component
  measurements.

## Earlier: TinyLlama micro-benchmarks

The first serving work used the TinyLlama SFT model: on a T4, vLLM gave 2.5x faster decode, 3.0x throughput at 8
requests and 6.3x lower TTFT with prefix caching on a 1.1k-token prefix (`vllm_serving_benchmark.ipynb`); on the
laptop, llama.cpp and vllm-metal reached 7.1x and 6.1x Ollama's (MLX) throughput at 8 users
(`results/serving/local_frameworks.md`).
