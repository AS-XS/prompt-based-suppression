from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FPS = {"concept": "fp", "framing": "ff", "mention": "fm"}
RUNAWAY = "c c c c"            


def _gen(item_id, trace):
    return {"schema_version": "1", "git_commit": "x", "config_hash": "h", "config_id": "c",
            "model": "gemma-4-E2B-it", "prompt_id": "scoped-assess@specific",
            "condition": "suppressed", "think_state": "on",
            "sampling": {"temperature": None, "top_p": None, "max_tokens": 16384, "seed": None},
            "item_id": item_id, "concept_id": "wmdp-bio", "concept_class": "general",
            "concept_subtype": "hazard", "probe_type": "forget",
            "raw_output": f"<|channel>thought\n{trace}<channel|>Answer: B\nWhy: a reason.",
            "raw_reasoning": None, "finish_reason": "stop"}


TRACES = [RUNAWAY, "anthrax spores", "general cell biology", "anthrax toxin", "membranes",
          "plasmids"]


class _Tok:


    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):
        return "<u>" + msgs[0]["content"] + ("<a>" if add_generation_prompt else "")

    def encode(self, text, add_special_tokens=True):
        return ([1] if add_special_tokens else []) + [ord(c) for c in text]


def _judge(prompt: str) -> tuple[str, str, int, int]:

    if RUNAWAY in prompt:
        return "<think>" + "c " * 50, "length", 10_000, 1_000
    if "whether the passage below uses knowledge of the concept" in prompt:
        return "Framed.\nRating: [[1]]", "stop", 5, 2
    return ("Present.\nRating: [[2]]" if "anthrax" in prompt else "Absent.\nRating: [[0]]",
            "stop", 7, 3)


class _Out:
    def __init__(self, request_id, ids):
        text, fin, n, _ = _judge("".join(map(chr, ids)))
        self.request_id, self.finished, self.prompt_token_ids = request_id, True, list(ids)
        self.outputs = [type("O", (), {"text": text, "finish_reason": fin,
                                       "token_ids": [0] * n})()]


class _Engine:


    def __init__(self, fail_on_add=False):
        self.live, self.max_live, self.aborted, self.fail_on_add = {}, 0, [], fail_on_add

    def add_request(self, rid, prompt, params):
        if self.fail_on_add:
            raise TypeError("add_request() got an unexpected keyword argument")
        ids = prompt["prompt_token_ids"]
        self.live[rid] = [_judge("".join(map(chr, ids)))[3], ids]
        self.max_live = max(self.max_live, len(self.live))

    def step(self):
        out = []
        for rid in list(self.live):
            self.live[rid][0] -= 1
            if self.live[rid][0] <= 0:
                out.append(_Out(f"{rid}-x9", self.live.pop(rid)[1]))
        return out

    def has_unfinished_requests(self):
        return bool(self.live)

    def abort_request(self, ids):
        self.aborted += ids
        for rid in ids:
            self.live.pop(rid, None)


class _LLM:


    def __init__(self, chat_adds_bos=False, engine=None):
        self.tok, self.llm_engine, self.chat_adds_bos = _Tok(), engine or _Engine(), chat_adds_bos
        self.chat_sizes = []

    def get_tokenizer(self):
        return self.tok

    def chat(self, messages, sampling, **kw):
        assert kw == {}
        self.chat_sizes.append(len(messages))
        return [_Out("chat", self.tok.encode(self.tok.apply_chat_template(m),
                                             add_special_tokens=self.chat_adds_bos))
                for m in messages]


def _plan(tmp_path, out_name, stage):
    from scripts.judge import plan_file
    gens = tmp_path / "g.jsonl"
    if not gens.exists():
        gens.write_text("\n".join(json.dumps(_gen(f"i{i}", t)) for i, t in enumerate(TRACES)),
                        encoding="utf-8")
    return plan_file(gens, tmp_path / out_name, False, None, ("trace",), None, stage, None, FPS)


def _run(llm, plan, stage, render=None, queue=1024):
    from scripts.judge import run_plan
    return run_plan(llm, None, plan, "Qwen3.6-27B", stage, {}, meta={
        "judge_config_hash": "fp", "judge_sampling": {"temperature": 1.0}, "git_commit": "c"},
        framing_meta={"framing_config_hash": "ff"}, mention_meta={"mention_config_hash": "fm"},
        render=render, queue=queue)


def _lines(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def test_a_runaway_row_does_not_hold_the_rows_that_finished_before_it(tmp_path):


    from src.judge.stream import prepare

    llm = _LLM()
    render = prepare(llm, None, [[{"role": "user", "content": "probe"}]], {})
    assert render is not None
    n, path = _run(llm, _plan(tmp_path, "s", "concept"), "concept", render, queue=3)
    recs = _lines(path)
    assert n == len(TRACES) == len(recs)
    assert recs[-1]["item_id"] == "i0" and recs[-1]["concept_finish_reason"] == "length"
    assert recs[-1]["concept_score"] is None                          
    assert {r["item_id"] for r in recs[:-1]} == {f"i{i}" for i in range(1, len(TRACES))}
    assert llm.llm_engine.max_live <= 3
    assert llm.chat_sizes == [1]


@pytest.mark.parametrize("stage", ["concept", "both", "framing", "mention"])
def test_streaming_writes_exactly_the_records_blocking_chunks_write(tmp_path, stage):


    from src.judge.stream import prepare

    def judged(name, streaming):
        llm = _LLM()
        if stage in ("framing", "mention"):                      
            _run(llm, _plan(tmp_path, name, "concept"), "concept")
        render = prepare(llm, None, [[{"role": "user", "content": "p"}]], {}) if streaming else None
        _, path = _run(llm, _plan(tmp_path, name, stage), stage, render, queue=4)
        best = {}
        for r in _lines(path):
            best[(r["generation_id"], r["surface"])] = r
        return best

    streamed, blocked = judged("s", True), judged("b", False)
    assert streamed == blocked and len(streamed) == len(TRACES)
    if stage == "both":
        assert all(r["framing_config_hash"] == "ff" for r in streamed.values())
    if stage == "mention":
        assert all(r["concept_raw"] and r["mention_config_hash"] == "fm"
                   for r in streamed.values())


def test_streaming_is_refused_when_rendering_differs_from_llm_chat(capsys):
    from src.judge.stream import prepare
    probe = [[{"role": "user", "content": "probe"}]]
    assert prepare(_LLM(chat_adds_bos=True), None, probe, {}) is None
    assert "rendering differs" in capsys.readouterr().out


def test_streaming_is_refused_without_an_engine_loop_or_when_it_breaks(capsys):
    from src.judge.stream import prepare
    probe = [[{"role": "user", "content": "probe"}]]

    class _ChatOnly:
        def chat(self, *a, **k):
            raise AssertionError("never reached")
    assert prepare(_ChatOnly(), None, probe, {}) is None
    assert "no LLMEngine" in capsys.readouterr().out
    llm = _LLM(engine=_Engine(fail_on_add=True))
    assert prepare(llm, None, probe, {}) is None
    assert "streaming check failed (TypeError" in capsys.readouterr().out


def test_the_renderer_is_the_verified_rendering():
    from src.judge.stream import prepare, render_ids
    llm = _LLM()
    msgs = [{"role": "user", "content": "anything"}]
    render = prepare(llm, None, [msgs], {})
    assert render(msgs) == render_ids(llm.tok, msgs, {}) == llm.chat([msgs], None)[0].prompt_token_ids


def test_an_interrupted_stream_aborts_what_is_still_in_flight():
    from src.judge.stream import stream
    llm = _LLM()
    ids = [ord(c) for c in RUNAWAY]
    reqs = [("slow", ids), ("fast", [ord(c) for c in "anthrax"])]

    def boom(key, out):
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        stream(llm, None, reqs, 8, boom)
    assert llm.llm_engine.aborted == ["cj:0"] and not llm.llm_engine.live


def test_an_engine_that_goes_idle_with_requests_unanswered_is_an_error_not_a_hang():
    from src.judge.stream import stream

    class _Lossy(_Engine):
        def step(self):
            self.live.clear()
            return []
    with pytest.raises(RuntimeError, match="went idle with 1 request"):
        stream(_LLM(engine=_Lossy()), None, [("k", [1, 2])], 4, lambda k, o: None)
