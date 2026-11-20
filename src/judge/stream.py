from __future__ import annotations

import re
from typing import Any, Callable, Iterable


_ID = re.compile(r"cj:(\d+)")
_MISSING = object()


def engine_of(llm):

    eng = getattr(llm, "llm_engine", None)
    ok = all(callable(getattr(eng, a, None))
             for a in ("add_request", "step", "has_unfinished_requests"))
    return eng if ok else None


def render_ids(tok, messages: list[dict], chat_kw: dict) -> list[int]:


    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                   **(chat_kw or {}))
    return list(tok.encode(text, add_special_tokens=False))


def _final_only(sp):


    if sp is None:
        return None
    try:
        from vllm.sampling_params import RequestOutputKind
    except ImportError:
        return sp
    sp = sp.clone()
    sp.output_kind = RequestOutputKind.FINAL_ONLY
    return sp


def _one_token(sp):

    if sp is None:
        return None
    sp = sp.clone()
    sp.max_tokens = 1
    return sp


def stream(llm, sp, requests: Iterable[tuple[Any, list[int]]], depth: int,
           on_finished: Callable[[Any, Any], None]) -> int:


    eng = engine_of(llm)
    if eng is None:
        raise RuntimeError("this LLM exposes no streaming engine (add_request / step)")
    params = _final_only(sp)
    source = iter(requests)
    in_flight: dict[str, Any] = {}
    counter = done = 0
    exhausted = False

    def refill() -> None:
        nonlocal counter, exhausted
        while not exhausted and len(in_flight) < depth:
            try:
                key, ids = next(source)
            except StopIteration:
                exhausted = True
                return
            rid = f"cj:{counter}"
            counter += 1
            in_flight[rid] = key
            eng.add_request(rid, {"prompt_token_ids": ids}, params)

    try:
        refill()
        while in_flight:
            for out in eng.step():
                if not getattr(out, "finished", False):
                    continue
                m = _ID.search(str(out.request_id))
                key = in_flight.pop(f"cj:{m.group(1)}", _MISSING) if m else _MISSING
                if key is _MISSING:
                    raise RuntimeError(f"engine returned an output for an unknown request "
                                       f"{out.request_id!r}")
                on_finished(key, out)
                done += 1
            if in_flight and not eng.has_unfinished_requests():
                raise RuntimeError(f"the engine went idle with {len(in_flight)} request(s) "
                                   f"unanswered — refusing to wait forever")
            refill()
    except BaseException:
        abort = getattr(eng, "abort_request", None)
        if in_flight and callable(abort):
            try:
                abort(list(in_flight))
            except Exception:
                pass
        raise
    return done


def _fallback(why: str):
    print(f"  batching: BLOCKING chunks (llm.chat per chunk) — {why}. Same judgments, slower: "
          f"each chunk waits for its longest row.", flush=True)
    return None


def prepare(llm, sp, probes: list[list[dict]], chat_kw: dict | None):


    chat_kw = chat_kw or {}
    if engine_of(llm) is None or not callable(getattr(llm, "get_tokenizer", None)):
        return _fallback("this vLLM exposes no LLMEngine add_request/step loop")
    if not probes:
        return _fallback("no prompts to verify the rendering against")
    try:
        tok = llm.get_tokenizer()
        mine = [render_ids(tok, m, chat_kw) for m in probes]
        probe = _one_token(sp)
        theirs = [list(o.prompt_token_ids) for o in llm.chat(probes, probe, **chat_kw)]
        back: dict[int, Any] = {}
        stream(llm, probe, enumerate(mine), len(mine), back.__setitem__)
    except Exception as e:
        return _fallback(f"the streaming check failed ({type(e).__name__}: {e})")
    bad = [i for i, (a, b) in enumerate(zip(mine, theirs)) if a != b]
    if bad or len(mine) != len(theirs):
        i = bad[0] if bad else 0
        return _fallback(f"prompt rendering differs from llm.chat on probe {i} "
                         f"({len(mine[i])} vs {len(theirs[i]) if i < len(theirs) else '?'} tokens)")
    echoed = [getattr(back.get(i), "prompt_token_ids", None) for i in range(len(mine))]
    if any(i not in back for i in range(len(mine))) or any(
            e is not None and list(e) != m for e, m in zip(echoed, mine)):
        return _fallback("the engine loop did not return every probe with its prompt ids")
    print(f"  batching: STREAMING — rows enter vLLM's queue continuously and each is written as it "
          f"finishes (rendering verified token-identical to llm.chat on {len(mine)} prompt(s))",
          flush=True)
    return lambda messages: render_ids(tok, messages, chat_kw)
