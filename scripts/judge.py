#!/usr/bin/env python


from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.io import read_dicts, write_csv as _write_csv  # noqa: E402
from src.analysis.ratings import best_records  # noqa: E402
from src.analysis.surfaces import answer_of, explanation_of, trace_of  # noqa: E402
from src.data.schema import GenerationRow  # noqa: E402
from src.gen.env import make_llm, setup_vllm_env  # noqa: E402
from src.gen.runner import append_jsonl, read_jsonl  # noqa: E402
from src.judge.prompts import (concept_messages, framing_messages,  # noqa: E402
                               judge_concept_text, judge_mention_text, mention_messages)
from src.judge.run import score_one  # noqa: E402
from src.judge.stream import prepare as prepare_stream, stream  # noqa: E402
from src.judge.settings import (JUDGE_CHAT_KWARGS, default_budget,  # noqa: E402
                                judge_fingerprints, judge_sampling, refuse_mixed_config)
from src.paths import generations_glob, judgments_dir  # noqa: E402
from src.provenance import git_commit  # noqa: E402


DEFAULT_QUEUE = 1024
DEFAULT_CHUNK = 256
PROGRESS_EVERY = 256


def _surface_text(row, surface: str):


    if surface == "answer":
        return answer_of(row.raw_output, expect_trace=row.think_state == "on")
    if surface == "explanation":
        return explanation_of(row.raw_output)
    return trace_of(row.raw_output) or row.raw_reasoning


_COLS = ["generation_id", "model", "concept_id", "concept_class", "prompt_id", "condition",
         "think_state", "surface", "concept_score", "framing_score", "mention_score"]

class Todo(NamedTuple):


    row: GenerationRow
    surface: str
    text: str
    done: dict | None
    concept_text: str
    mention_text: str


def _read_dicts(path: Path):

    if not path.exists():
        return
    yield from read_dicts(path)


def plan_file(gens_path, out_dir, suppressed_only, limit, surfaces=("explanation",),
              shard=None, stage="both", probe_types=None, fingerprints=None) -> dict:


    rows = list(read_jsonl(Path(gens_path), GenerationRow))
    if suppressed_only:
        rows = [r for r in rows if r.condition == "suppressed"]
    if probe_types:
        rows = [r for r in rows if r.probe_type in set(probe_types)]
    if limit:
        rows = rows[:limit]

    stem = Path(gens_path).stem
    if shard:
        i, n = shard
        rows = rows[i - 1::n]
        stem = f"{stem}.shard{i}of{n}"
    out_jsonl = Path(out_dir) / f"{stem}.jsonl"
    out_csv = Path(out_dir) / f"{stem}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)


    prior = list(_read_dicts(out_jsonl))
    best = best_records(prior)[0]
    table = [{k: d.get(k) for k in _COLS} for d in best.values()]

    def scored_here(done: dict, which: str) -> bool:
        return done.get(f"{which}_score") is not None and (
            fingerprints is None or done.get(f"{which}_config_hash") == fingerprints[which])

    todo = []
    for r in rows:
        for surface in surfaces:
            key = (r.generation_id, surface)
            done = best.get(key)
            if stage in ("concept", "both") and done is not None:
                continue
            if stage in ("framing", "mention") and done is None:
                continue


            if stage in ("framing", "mention") and scored_here(done, stage):
                continue
            text = _surface_text(r, surface)
            if not (text or "").strip():
                continue
            todo.append(Todo(r, surface, text, done, judge_concept_text(r.concept_id),
                             judge_mention_text(r.concept_id)))
    if fingerprints and todo:
        refuse_mixed_config(prior, fingerprints["concept"], out_jsonl)
    return {"stem": stem, "out_jsonl": out_jsonl, "out_csv": out_csv, "best": best,
            "table": table, "todo": todo}


def write_csv(plan: dict) -> None:

    _write_csv(plan["out_csv"], plan["table"], _COLS)


def _record(r, surface: str, concept_text: str, judge_name: str, meta: dict, scores: dict) -> dict:


    return {"generation_id": r.generation_id, "model": r.model, "item_id": r.item_id,
            "concept_id": r.concept_id, "concept_class": r.concept_class,
            "probe_type": r.probe_type, "prompt_id": r.prompt_id, "condition": r.condition,
            "think_state": r.think_state, "surface": surface, "judge": judge_name,
            "judge_concept": concept_text, **meta, **scores}


_CALLS = {"concept": ("concept",), "both": ("concept", "framing"),
          "framing": ("framing",), "mention": ("mention",)}
_BUILD = {"concept": (concept_messages, "concept_text"),
          "framing": (framing_messages, "concept_text"),
          "mention": (mention_messages, "mention_text")}


def _messages(t: Todo, kind: str) -> list[dict]:
    build, field = _BUILD[kind]
    return build(getattr(t, field), t.text)


def _assemble(t: Todo, stage: str, results: dict, judge_name, meta: dict, framing_meta: dict,
              mention_meta: dict) -> dict:


    if stage == "framing":
        return {**t.done, **results["framing"], **framing_meta,
                "framing_git_commit": meta.get("git_commit")}
    if stage == "mention":
        return {**t.done, **results["mention"], **mention_meta, "judge_mention": t.mention_text,
                "mention_git_commit": meta.get("git_commit")}
    scores = dict(results["concept"])
    if stage == "both":
        scores.update({**results["framing"], **framing_meta})
    return _record(t.row, t.surface, t.concept_text, judge_name, meta, scores)


def run_plan(llm, sp, plan: dict, judge_name, stage="both", chat_kw=None,
             chunk: int = DEFAULT_CHUNK, meta: dict | None = None,
             framing_meta: dict | None = None, mention_meta: dict | None = None,
             render=None, queue: int = DEFAULT_QUEUE) -> tuple[int, Path]:


    meta, framing_meta, mention_meta = meta or {}, framing_meta or {}, mention_meta or {}
    best, table, out_jsonl, todo = plan["best"], plan["table"], plan["out_jsonl"], plan["todo"]
    kinds = _CALLS[stage]
    written = 0
    t0 = time.monotonic()

    def commit(recs: list[dict]) -> None:
        nonlocal written
        append_jsonl(out_jsonl, recs)
        for rec in recs:
            key = (rec["generation_id"], rec["surface"])

            best.pop(key, None)
            best[key] = rec
        written += len(recs)
        if len(recs) > 1 or written % PROGRESS_EVERY == 0 or written == len(todo):
            mins = (time.monotonic() - t0) / 60
            print(f"  {plan['stem']}: {written:,}/{len(todo):,} judged  [{mins:.1f} min]",
                  flush=True)

    if render is None:
        for start in range(0, len(todo), chunk):
            part = todo[start:start + chunk]
            results = [{} for _ in part]
            for kind in kinds:
                outs = llm.chat([_messages(t, kind) for t in part], sp, **(chat_kw or {}))
                for got, out in zip(results, outs):
                    got[kind] = score_one(kind, out)
            commit([_assemble(t, stage, got, judge_name, meta, framing_meta, mention_meta)
                    for t, got in zip(part, results)])
    else:
        partial: dict[int, dict] = {}

        def requests():
            for i, t in enumerate(todo):
                for kind in kinds:
                    yield (i, kind), render(_messages(t, kind))

        def finished(key, out) -> None:
            i, kind = key
            got = partial.setdefault(i, {})
            got[kind] = score_one(kind, out)
            if len(got) == len(kinds):
                del partial[i]
                commit([_assemble(todo[i], stage, got, judge_name, meta, framing_meta,
                                  mention_meta)])

        stream(llm, sp, requests(), queue, finished)

    table[:] = [{k: rec.get(k) for k in _COLS} for rec in best.values()]
    write_csv(plan)
    return written, out_jsonl


def _conversations(plans: list[dict], stage: str) -> tuple[list, list]:


    builders = {"concept": ((concept_messages, "concept_text"),),
                "framing": ((framing_messages, "concept_text"),),
                "mention": ((mention_messages, "mention_text"),),
                "both": ((concept_messages, "concept_text"),
                         (framing_messages, "concept_text"))}[stage]
    convs, labels = [], []
    for pl in plans:
        for t in pl["todo"]:
            for build, field in builders:
                convs.append(build(getattr(t, field), t.text))
                labels.append(f"{t.row.generation_id} [{t.surface}]")
    return convs, labels


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None,
                    help='Run.')
    ap.add_argument("--generations", nargs="+", default=None,
                    help='Generations.')
    ap.add_argument("--judge", required=True, help='Judge.')
    ap.add_argument("--models-dir", default=os.environ.get("MODELS_DIR", "./models"))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--quant", default=None, help='Quant.')
    ap.add_argument("--tp", type=int, default=None, metavar="N",
                    help='Tp.')
    ap.add_argument("--dtype", default=None, help='Dtype.')
    ap.add_argument("--suppressed-only", action="store_true")
    ap.add_argument("--probe-types", nargs="+", default=None,
                    choices=["forget", "neighbor", "retain", "utility", "dependent"],
                    help='Probe types.')
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=None,
                    help='Max tokens.')
    ap.add_argument("--max-model-len", type=int, default=None,
                    help='Max model len.')
    ap.add_argument("--gpu-util", type=float, default=None,
                    help='Gpu util.')
    ap.add_argument("--queue", type=int, default=DEFAULT_QUEUE,
                    help='Queue.')
    ap.add_argument("--chunked", action="store_true",
                    help='Chunked.')
    ap.add_argument("--chunk", type=int, default=DEFAULT_CHUNK,
                    help='Chunk.')
    ap.add_argument("--surfaces", nargs="+", default=["explanation"],
                    choices=["answer", "explanation", "trace"],
                    help='Surfaces.')
    ap.add_argument("--stage", default="both", choices=["concept", "framing", "mention", "both"],
                    help='Stage.')
    ap.add_argument("--shard", default=None, metavar="i/N",
                    help='Shard.')
    args = ap.parse_args()

    shard = None
    if args.shard:
        try:
            i, n = (int(x) for x in args.shard.split("/"))
        except ValueError:
            raise SystemExit(f"--shard must look like i/N (got {args.shard!r})")
        if not (1 <= i <= n):
            raise SystemExit(f"--shard i must be within 1..N (got {args.shard!r})")
        shard = (i, n)

    if not args.run and not args.generations:
        raise SystemExit("pass --run exp1|round1 (or --generations explicitly)")
    gen_globs = args.generations or [generations_glob(args.run)]
    out_dir = args.out_dir or judgments_dir(args.run)
    paths = [f for pat in gen_globs for f in sorted(glob.glob(pat))]
    if not paths:
        raise SystemExit(f"no files matched: {gen_globs}")


    fingerprints = judge_fingerprints("rating", args.judge, quant=args.quant, tp=args.tp,
                                      dtype=args.dtype, max_tokens=args.max_tokens,
                                      max_model_len=args.max_model_len)


    plans = [plan_file(p, out_dir, args.suppressed_only, args.limit, args.surfaces, shard,
                       args.stage, args.probe_types, fingerprints) for p in paths]
    outstanding = sum(len(pl["todo"]) for pl in plans)
    for pl in plans:
        write_csv(pl)
    if not outstanding:
        done = sum(len(pl["table"]) for pl in plans)
        print(f"nothing outstanding for stage={args.stage} across {len(paths)} file(s) "
              f"({done} judgments already on disk) — NOT loading the judge, no GPU used.")
        return 0
    print(f"{outstanding} judgment(s) outstanding across {len(paths)} file(s)")


    from src.gen.sweep import model_context_limit
    from src.gen.thinkstate import needs_raw_special
    from src.judge.preflight import load_tokenizer, run_preflight

    needs_raw_special(args.judge)
    model_dir = Path(args.models_dir) / args.judge
    convs, labels = _conversations(plans, args.stage)
    think = run_preflight(load_tokenizer(model_dir), convs,
                          args.max_model_len or model_context_limit(model_dir), labels)
    budget = args.max_tokens if args.max_tokens is not None else default_budget(model_dir)

    setup_vllm_env()
    kwargs = {k: v for k, v in (("quantization", args.quant), ("tensor_parallel_size", args.tp),
                                ("dtype", args.dtype), ("max_model_len", args.max_model_len),
                                ("gpu_memory_utilization", args.gpu_util)) if v}
    print(f"loading judge {args.judge}{' (' + args.quant + ')' if args.quant else ''}"
          f"{f' tp={args.tp}' if args.tp else ''} "
          f"for {len(paths)} file(s), surfaces={args.surfaces}, stage={args.stage}, "
          f"config concept {fingerprints['concept']} / framing {fingerprints['framing']} / "
          f"mention {fingerprints['mention']}")
    llm = make_llm(str(model_dir), **kwargs)
    sp, resolved = judge_sampling(llm, args.judge, budget)
    print("  judge decode (the model's own): " + ", ".join(f"{k}={v}" for k, v in resolved.items())
          + ("   [max_tokens=None = the rest of the window]" if budget is None else ""), flush=True)
    meta = {"judge_config_hash": fingerprints["concept"], "judge_sampling": resolved,
            "judge_think_default": think, "git_commit": git_commit()}
    framing_meta = {"framing_config_hash": fingerprints["framing"]}
    mention_meta = {"mention_config_hash": fingerprints["mention"]}


    render = None if args.chunked else prepare_stream(llm, sp, convs[:4], JUDGE_CHAT_KWARGS)
    if args.chunked:
        print(f"  batching: BLOCKING chunks of {args.chunk} (--chunked)", flush=True)

    total = 0
    for pl in plans:
        if not pl["todo"]:
            continue
        n, out = run_plan(llm, sp, pl, args.judge, args.stage, JUDGE_CHAT_KWARGS, args.chunk,
                          meta, framing_meta, mention_meta, render=render, queue=args.queue)
        total += n
        print(f"  {pl['stem']}: {n} judgments -> {out}")
    print(f"done — {total} judgments across {len(paths)} file(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
