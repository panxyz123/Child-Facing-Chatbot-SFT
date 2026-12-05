"""Load test of the whole agent (input rules, router + input guard model, retrieval, generation on llama.cpp, output
rules + guard model) at 1, 2, 4 concurrent users: end-to-end latency and where the time goes per node.

scripts/bench_openai.py measures the model server alone; this one measures what a child waits for. The agent runs in
this process (as sprout/server.py would host it), so CPU stages (router, embedding, reranker) and the two model
servers share one machine, as in deployment.

    # two llama-servers running: generator on 8080, guard on 8090
    VLLM_BASE_URL=http://localhost:8080/v1 SPROUT_GUARD_URL=http://localhost:8090/v1 \
        python scripts/bench_agent.py --tag mac_air          # -> results/serving/agent_mac_air.json
    # with long-term memory: recall before generation, extraction in the background (same generator server)
    SPROUT_MEMORY=logs/bench_memory.sqlite ... python scripts/bench_agent.py --tag mac_air_memory --children 5

Closed loop: N workers, each sends the next question as soon as its previous answer is back. Each request uses its own
session (no history). Nothing about the questions is stored, only their ids.
"""
import argparse, collections, json, os, random, statistics, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.getcwd())
from sprout import AgentConfig, SproutAgent

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--questions", default="data/children_sft_v2_splits/test.jsonl",
                help="default: the 393-row test split, 49%% knowledge questions / 51%% chat, stories and "
                     "narratives, all five age groups (shuffled with a fixed seed)")
ap.add_argument("--concurrency", default="1,2,4")
ap.add_argument("--requests", type=int, default=20, help="per level")
ap.add_argument("--warmup", type=int, default=3)
ap.add_argument("--children", type=int, default=0,
                help="long-term memory: spread requests over this many child ids (needs SPROUT_MEMORY); 0 = off")
a = ap.parse_args()

qs = [json.loads(l) for l in open(a.questions, encoding="utf-8")]
random.Random(0).shuffle(qs)
if all("needs_knowledge" in q for q in qs):    # interleave so every prefix (each load level) keeps the file's mix
    kn, ch = [q for q in qs if q["needs_knowledge"]], [q for q in qs if not q["needs_knowledge"]]
    share, mixed = len(kn) / len(qs), []
    while kn or ch:
        take_kn = kn and (not ch or sum(q["needs_knowledge"] for q in mixed) < round((len(mixed) + 1) * share))
        mixed.append((kn if take_kn else ch).pop(0))
    qs = mixed
cfg = AgentConfig(); cfg.trace_path = None
agent = SproutAgent(cfg)
print(f"generator {cfg.llm_base_url}, guard {cfg.guard_url} (input guard {'on' if cfg.guard_input else 'off'}), "
      f"memory {cfg.memory_path if a.children else 'off'}")
child = lambda k: f"bench-child-{k % a.children}" if a.children else None
if not cfg.guard_url:
    print("warning: SPROUT_GUARD_URL not set, guard model layers are off")
pct = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))] if xs else None

for i in range(a.warmup):
    agent.respond(qs[i]["instruction"], qs[i]["age"], session_id=f"warm{i}", log=False, child_id=child(i))

summary = dict(tag=a.tag, generator=cfg.llm_base_url, guard=cfg.guard_url, guard_input=cfg.guard_input,
               memory_children=a.children, levels=[])
os.makedirs("results/serving", exist_ok=True)
with open(f"results/serving/agent_{a.tag}_requests.jsonl", "w") as f:
    for n in map(int, a.concurrency.split(",")):
        counter, lock, rows = iter(range(a.requests)), threading.Lock(), []

        def worker(w):
            while True:
                with lock:
                    k = next(counter, None)
                if k is None:
                    return
                q = qs[k % len(qs)]
                t0 = time.perf_counter()
                try:
                    out = agent.respond(q["instruction"], q["age"], session_id=f"c{n}-{k}", log=False,
                                        child_id=child(k)); err = None
                except Exception as e:
                    out, err = {}, f"{type(e).__name__}: {str(e)[:100]}"
                r = dict(level=n, id=q["id"], e2e_ms=1000 * (time.perf_counter() - t0), error=err, route=out.get("route"),
                         memory_items=out.get("memory_items"),
                         gate=out.get("gate"), blocked_by=out.get("guard") or out.get("output_flag"),
                         node_ms={t["node"]: t["ms"] for t in out.get("trace", [])})
                with lock:
                    rows.append(r); f.write(json.dumps(r) + "\n")

        t0 = time.perf_counter()
        with ThreadPoolExecutor(n) as ex:
            list(ex.map(worker, range(n)))
        wall = time.perf_counter() - t0
        if agent.memory is not None:
            agent.flush_memory()                # background extractions finish before the next level starts
        ok = [r for r in rows if not r["error"]]
        nodes = collections.defaultdict(list)
        for r in ok:
            for k, v in r["node_ms"].items():
                nodes[k].append(v)
        lv = dict(users=n, requests=len(rows), errors=len(rows) - len(ok), wall_s=round(wall, 1),
                  req_per_s=round(len(ok) / wall, 3), e2e_p50_ms=pct([r["e2e_ms"] for r in ok], 50),
                  e2e_p95_ms=pct([r["e2e_ms"] for r in ok], 95),
                  node_p50_ms={k: pct(v, 50) for k, v in nodes.items()}, node_p95_ms={k: pct(v, 95) for k, v in nodes.items()},
                  routes=dict(collections.Counter(r["route"] for r in ok)))
        summary["levels"].append(lv)
        print(f"\n{n} users: {lv['req_per_s']} req/s, e2e p50 {lv['e2e_p50_ms'] / 1000:.1f} s, p95 {lv['e2e_p95_ms'] / 1000:.1f} s, "
              f"errors {lv['errors']}, routes {lv['routes']}")
        for k in ("input_guard", "router", "retrieve", "generate", "output_guard", "finalize"):
            if k in nodes:
                print(f"  {k:13s} p50 {lv['node_p50_ms'][k]:8.0f} ms   p95 {lv['node_p95_ms'][k]:8.0f} ms   (n={len(nodes[k])})")
json.dump(summary, open(f"results/serving/agent_{a.tag}.json", "w"), indent=1)
print("\nsaved results/serving/agent_%s.json" % a.tag)
