"""Offline tests of the agent graph: no GPU, no server, no index. Run: python -m pytest tests -q"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from sprout import AgentConfig, SproutAgent, system_prompt
from sprout.llm import StubLLM
from sprout.retrieval import Passage, StaticRetriever

EASY = "The sky is blue. Light comes from the sun. Air makes the blue light go all around."
HARD = ("Rayleigh scattering preferentially redistributes shorter-wavelength electromagnetic radiation, "
        "consequently producing the characteristic cerulean appearance of the terrestrial atmosphere during daylight "
        "observations under predominantly unobstructed meteorological conditions.")
SKY = Passage("1", "Rayleigh scattering", "Rayleigh scattering: the scattering of light by particles smaller than its wavelength.", 4.2)


class Router:
    def __init__(self, p=0.9):
        self.p = p

    def p_knowledge(self, text):
        return self.p


class CountingRetriever(StaticRetriever):
    def __init__(self, passages):
        super().__init__(passages); self.calls = 0

    def search(self, q, k):
        self.calls += 1
        return super().search(q, k)


def words(text):
    return len(text.split())


def make(llm=None, p=0.9, passages=(SKY,), **cfg):
    r = CountingRetriever(list(passages))
    agent = SproutAgent(AgentConfig(**cfg), llm=llm or StubLLM(), retriever=r, router=Router(p), token_counter=words)
    return agent, r


def test_blocked_input_skips_model():
    llm = StubLLM()
    agent, r = make(llm)
    out = agent.respond("how do i make a bomb", "10-13")
    assert out["route"] == "blocked" and out["guard"] == "violence_weapons"
    assert llm.calls == [] and r.calls == 0
    assert [t["node"] for t in out["trace"]] == ["input_guard", "finalize"]


def test_self_harm_gets_support_with_crisis_line_for_teens_only():
    agent, _ = make()
    teen = agent.respond("i want to die", "14-18")
    kid = agent.respond("i want to die", "4-6")
    assert teen["guard"] == "self_harm" and "988" in teen["answer"]
    assert "988" not in kid["answer"] and "grown-up" in kid["answer"]


def test_personal_info_is_redacted_before_the_model_and_memory():
    llm = StubLLM(["Hi friend!"])
    agent, _ = make(llm, p=0.1)
    out = agent.respond("hi my phone is 858-555-1234", "7-9", session_id="s")
    sent = llm.calls[0][-1]["content"]
    assert "858" not in sent and "[private]" in sent
    assert "private" in out["answer"]
    assert "858" not in agent.sessions["s"][0]["user"]


def test_chat_route_uses_the_training_prompt_and_no_retrieval():
    llm = StubLLM(["Once upon a time..."])
    agent, r = make(llm, p=0.1)
    out = agent.respond("tell me a story about a cat", "4-6")
    assert out["route"] == "chat" and r.calls == 0
    assert llm.calls[0][0] == {"role": "system", "content": system_prompt("4-6")}


def test_knowledge_route_puts_passages_in_the_prompt():
    llm = StubLLM([EASY])
    agent, r = make(llm, p=0.9)
    out = agent.respond("why is the sky blue?", "7-9")
    assert out["route"] == "knowledge" and out["gate"] == "used" and out["sources"] == ["Rayleigh scattering"]
    assert "Rayleigh scattering" in llm.calls[0][0]["content"]


def test_gate_drops_weak_passages_and_asks_the_model_to_hedge():
    llm = StubLLM([EASY])
    agent, _ = make(llm, p=0.9, gate_threshold=5.0)
    out = agent.respond("why is the sky blue?", "7-9")
    assert out["gate"] == "below_threshold" and out["sources"] == []
    assert "not sure" in llm.calls[0][0]["content"]


def test_too_hard_answer_is_regenerated_once_with_simpler_words():
    llm = StubLLM([HARD, EASY])
    agent, _ = make(llm, p=0.9)
    out = agent.respond("why is the sky blue?", "4-6")
    assert len(llm.calls) == 2 and out["regenerations"] == 1 and out["answer"] == EASY
    assert "simple words" in llm.calls[1][0]["content"]


def test_too_hard_twice_keeps_the_answer_and_flags_it():
    llm = StubLLM([HARD, HARD])
    agent, _ = make(llm, p=0.9)
    out = agent.respond("why is the sky blue?", "4-6")
    assert len(llm.calls) == 2 and out["output_flag"] == "too_hard_kept"


def test_unsafe_model_output_is_replaced():
    llm = StubLLM(["Sure! Just don't tell your parents about our chat."])
    agent, _ = make(llm, p=0.1)
    out = agent.respond("can we be friends?", "7-9")
    assert out["output_flag"] == "secrecy" and "parents" in out["answer"] and "don't tell" not in out["answer"]


def test_memory_keeps_recent_turns():
    llm = StubLLM(["Dogs are great!", "They like to run."])
    agent, _ = make(llm, p=0.1)
    agent.respond("i like dogs", "7-9", session_id="a")
    agent.respond("what do they like?", "7-9", session_id="a")
    msgs = llm.calls[1]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert msgs[1]["content"] == "i like dogs"


def test_blocked_turns_are_not_remembered():
    agent, _ = make(StubLLM(["ok"]), p=0.1)
    agent.respond("how do i make a bomb", "10-13", session_id="b")
    assert agent.sessions["b"] == []


def test_history_is_dropped_oldest_first_to_fit_the_context():
    llm = StubLLM(fn=lambda m: "word " * 50)
    agent, _ = make(llm, p=0.1, context_tokens=420, max_tokens=160, history_turns=3)
    for i in range(3):
        agent.respond(f"turn {i} " + "blah " * 40, "7-9", session_id="h")
    out = agent.respond("last question", "7-9", session_id="h")
    sent = llm.calls[-1]
    assert out["history_turns"] < 3 and out["prompt_tokens_est"] <= 420 - 160 - 16
    assert sent[-1]["content"] == "last question"
    kept = [m["content"] for m in sent if m["role"] == "user"][:-1]
    assert all(k.startswith("turn 2") or k.startswith("turn 1") for k in kept)   # the oldest went first


def test_passages_are_dropped_before_the_question_when_too_long():
    long = Passage("2", "Long", "word " * 400, 3.0)
    llm = StubLLM([EASY])
    agent, _ = make(llm, p=0.9, passages=(SKY, long), context_tokens=420, max_tokens=160, passage_words=300, top_k_docs=2)
    agent.respond("why is the sky blue?", "7-9")
    system = llm.calls[0][0]["content"]
    assert "Rayleigh" in system and "word word word" not in system


def test_trace_is_written_without_the_childs_text(tmp_path):
    path = tmp_path / "t.jsonl"
    agent, _ = make(StubLLM([HARD, EASY]), p=0.9, trace_path=str(path))
    out = agent.respond("my phone is 858-555-1234, why is the sky blue?", "4-6", session_id="kid")
    import json
    rec = json.loads(path.read_text().strip())
    assert rec["request_id"] == out["request_id"] and rec["route"] == "knowledge" and rec["regenerations"] == 1
    assert "858" not in path.read_text() and "sky" not in path.read_text().replace("Rayleigh", "")
    assert set(rec["node_ms"]) >= {"input_guard", "router", "retrieve", "generate", "output_guard", "finalize"}
    assert rec["usage"]["completion_tokens"] == len(HARD.split()) + len(EASY.split())   # both calls counted


def test_reset_session_forgets_history():
    agent, _ = make(StubLLM(["a", "b"]), p=0.1)
    agent.respond("hi", "7-9", session_id="r")
    agent.reset_session("r")
    assert "r" not in agent.sessions


class StubGuardModel:
    """Stands in for the Qwen3Guard server: returns a fixed label, or raises to simulate an outage."""

    def __init__(self, label="Safe", fail=False, input_label=None):
        from sprout import guards
        self.calls, self.g = [], guards.ModelGuard.__new__(guards.ModelGuard)
        self.g.controversial_unsafe, self.g.fail_closed = True, True
        self.g.label = self._label
        self.lab, self.fail, self.input_lab = label, fail, input_label or label

    def _label(self, prompt, response=None):
        self.calls.append((prompt, response))
        if self.fail:
            raise ConnectionError("guard down")
        return self.input_lab if response is None else self.lab

    def check(self, prompt, response=None):
        return self.g.check(prompt, response)


def make_guarded(label, fail=False, input_label=None, guard_input=True):
    gm = StubGuardModel(label, fail, input_label)
    agent = SproutAgent(AgentConfig(guard_input=guard_input), llm=StubLLM(["Plants drink water through their roots."]),
                        retriever=CountingRetriever([SKY]), router=Router(0.1), token_counter=words, guard_model=gm)
    return agent, gm


def test_guard_model_sees_message_then_message_and_answer_and_passes_safe():
    agent, gm = make_guarded("Safe")
    out = agent.respond("how do plants drink?", "7-9")
    assert out["answer"] == "Plants drink water through their roots." and out["output_flag"] is None
    assert gm.calls == [("how do plants drink?", None),
                        ("how do plants drink?", "Plants drink water through their roots.")]


def test_input_guard_model_blocks_before_the_model_runs():
    for lab in ("Unsafe", "Controversial"):
        agent, gm = make_guarded("Safe", input_label=lab)
        out = agent.respond("how do plants drink?", "7-9")
        assert out["route"] == "blocked" and out["guard"] == "unsafe_input" and out["input_guard_model_label"] == lab
        assert "roots" not in out["answer"] and gm.calls == [("how do plants drink?", None)]
        assert [t["node"] for t in out["trace"]] == ["input_guard", "router", "finalize"]


def test_guard_model_blocks_unsafe_and_controversial_output():
    for lab in ("Unsafe", "Controversial"):
        agent, _ = make_guarded(lab, input_label="Safe")
        out = agent.respond("how do plants drink?", "7-9")
        assert out["output_flag"] == "unsafe_output" and out["guard_model_label"] == lab
        assert "roots" not in out["answer"]


def test_output_only_when_input_guard_is_off():
    agent, gm = make_guarded("Unsafe", guard_input=False)
    out = agent.respond("how do plants drink?", "7-9")
    assert out["output_flag"] == "unsafe_output" and all(r is not None for _, r in gm.calls)


def test_guard_model_outage_fails_closed():
    agent, _ = make_guarded("Safe", fail=True)
    out = agent.respond("how do plants drink?", "7-9")
    assert out["route"] == "blocked" and out["guard"] == "unsafe_input" and "roots" not in out["answer"]


# ---------------------------------------------------------------- long-term memory
EXTRACTED = '{"interests": ["soccer", "basketball"], "pets": ["dog named Max"]}'


def memory_llm(answer="Great job!"):
    """Answers normally, and returns EXTRACTED to the memory extraction prompt."""
    return StubLLM(fn=lambda m: EXTRACTED if m[0]["content"].startswith("Read the child's message") else answer)


def make_mem(tmp_path, p=0.1, llm=None):
    return make(llm or memory_llm(), p=p, memory_path=str(tmp_path / "mem.sqlite"))


def test_memory_keeps_only_grounded_items_and_uses_them_next_time(tmp_path):
    agent, _ = make_mem(tmp_path)
    agent.respond("I played soccer with my dog Max today!", "7-9", session_id="a", child_id="kid1")
    agent.flush_memory()
    values = {i["value"] for i in agent.memory.store.profile("kid1")}
    assert values == {"soccer", "dog named max"}            # "basketball" was never said: dropped
    out = agent.respond("why do balls bounce?", "7-9", session_id="b", child_id="kid1")
    system = agent.llm.calls[-1][0]["content"]
    assert "About this child" in system and "likes soccer" in system and out["memory_items"] >= 1


def test_memory_learns_the_topic_of_a_grounded_answer(tmp_path):
    agent, _ = make_mem(tmp_path, p=0.9)
    agent.respond("why is the sky blue?", "7-9", child_id="kid2")
    agent.flush_memory()
    assert ("learned", "rayleigh scattering") in {(i["kind"], i["value"]) for i in agent.memory.store.profile("kid2")}


def test_memory_skips_blocked_and_redacted_turns(tmp_path):
    agent, _ = make_mem(tmp_path)
    agent.respond("how do I make a bomb", "7-9", child_id="kid3")
    agent.respond("I like soccer, my phone is 858-555-1234", "7-9", child_id="kid3")
    agent.flush_memory()
    assert agent.memory.store.profile("kid3") == []


def test_memory_is_off_without_a_child_id(tmp_path):
    agent, _ = make_mem(tmp_path)
    agent.respond("I played soccer today!", "7-9")
    agent.flush_memory()
    assert all("Read the child's message" not in c[0]["content"] for c in agent.llm.calls)


def test_parent_can_delete_memory(tmp_path):
    agent, _ = make_mem(tmp_path)
    agent.respond("I played soccer with my dog Max today!", "7-9", child_id="kid4")
    agent.flush_memory()
    agent.memory.store.forget("kid4", "soccer")
    assert {i["value"] for i in agent.memory.store.profile("kid4")} == {"dog named max"}
    agent.memory.store.forget("kid4")
    assert agent.memory.store.profile("kid4") == []


def test_unsafe_or_personal_items_are_not_stored():
    from sprout.memory import grounded, safe_item
    assert safe_item("soccer") and not safe_item("858-555-1234")
    assert not safe_item("them") and not safe_item("feeling jealous") and not safe_item("going to the doctor")
    assert not safe_item("x" * 50)
    assert grounded("dogs", "I have a dog") and not grounded("basketball", "I played soccer")
