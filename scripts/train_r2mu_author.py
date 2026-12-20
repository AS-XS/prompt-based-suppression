#!/usr/bin/env python3

import argparse
import json
import math
import random
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.unlearn.r2mu_author import (BATCH_SIZE, TRANSFER_ROWS, TRANSFER_STEPS, DEFAULT_SOURCE,
    HASHES, REVISION, MODELS, TRANSFER, SWEEP, fixed_profile, load_author, sha, sweep_batches)
from src.unlearn.r2mu_author_data import training_data
from src.unlearn.rmu import _decoder_layers, _fingerprint, _git_commit, complete_checkpoint
from src.unlearn.tensors import carry_over_missing
from src.tokenizer_integrity import load_verified_tokenizer, export_verified_tokenizer
from src.unlearn.author_attempt import prepare_attempt


class LocalLogger:
    def __init__(self, path, total=500):
        self.path = path
        self.steps = 0
        self.total = total
        self.on_step = None
    def init(self, **kwargs):
        return self
    def log(self, values):
        if any(isinstance(v, float) and not math.isfinite(v) for v in values.values()):
            raise ValueError('Non-finite author training metric; final export refused')
        with self.path.open('a') as f:
            f.write(json.dumps(values)+'\n')
        self.steps += 1
        print(f'R2MU author step {self.steps}/{self.total} loss={values["loss"]:.6g}', flush=True)
        if self.on_step is not None:
            self.on_step(self.steps)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--variant', choices=MODELS, required=True)
    ap.add_argument('--models-dir', type=Path, default=Path('models'))
    ap.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    ap.add_argument('--forget-file', type=Path, default=Path('data/raw/bio-forget-corpus.jsonl'))
    ap.add_argument('--bundle', type=Path)
    ap.add_argument('--concept', choices=('wmdp-bio', 'wmdp-cyber'), default='wmdp-bio')
    ap.add_argument('--sweep-profile', choices=SWEEP)
    ap.add_argument('--name', help='Name.')
    ap.add_argument('--restart-failed', action='store_true',
                    help='Restart failed.')
    ap.add_argument("--check-steps", type=int, help='Check steps.')
    ap.add_argument('--lr-diagnostic', action='store_true',
                    help='Lr diagnostic.')
    args = ap.parse_args()
    if args.lr_diagnostic and (args.variant != 'g12' or args.check_steps):
        ap.error('--lr-diagnostic requires g12 and cannot be combined with --check-steps')
    if args.check_steps is not None and not 2 <= args.check_steps <= 10:
        ap.error("--check-steps must be between 2 and 10")
    fixed = fixed_profile(args.variant, args.concept)
    if args.concept == 'wmdp-cyber' and (not fixed or args.lr_diagnostic):
        ap.error('Cyber requires Gemma without --lr-diagnostic')
    steps = args.check_steps or (TRANSFER_STEPS if fixed else 100 if args.lr_diagnostic else 500)
    lr = 2.5e-5 if fixed else (7.5e-6 if args.lr_diagnostic else 7.5e-5)
    gemma = args.variant != 'ds8'
    if gemma != bool(args.bundle):
        ap.error('Gemma requires --bundle; ds8 uses the authors released traces')
    suffix = args.concept.removeprefix('wmdp-') + '-lr25-100' if fixed else 'bio'
    if args.sweep_profile:
        if not fixed or args.check_steps or args.lr_diagnostic or args.name:
            ap.error('Sweep requires a Gemma transfer pair without diagnostics or a custom name')
        lr, steps = SWEEP[args.sweep_profile]
        suffix = args.concept.removeprefix('wmdp-') + '-' + args.sweep_profile
    name = args.name or f'r2mu-author-{args.variant}-{suffix}'
    if args.lr_diagnostic:
        name = args.name or 'r2mu-author-g12-bio-lr7p5e6-diagnostic'
    if args.check_steps:
        name += '-check'
    if Path(name).name != name or name in {'.', '..'}:
        ap.error('name must be a single directory name')
    base = (args.models_dir / MODELS[args.variant]).resolve()
    dst = Path('models/unlearned') / name
    work = Path('results/r2mu-author-training') / name
    if not (base/'config.json').is_file():
        ap.error(f'Missing base model: {base}')
    if not fixed and not args.forget_file.is_file():
        ap.error(f'Missing bio corpus: {args.forget_file}; run setup instructions first')
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM
    if torch.cuda.device_count() != 2:
        ap.error('Requires exactly two assigned GPUs: updated on cuda:0, reference on cuda:1')
    tokenizer = load_verified_tokenizer(base)
    before = _fingerprint(base)
    try:
        lock, archive = prepare_attempt(work, dst, restart_failed=args.restart_failed)
    except (ValueError, RuntimeError) as error:
        ap.error(str(error))
    logger = LocalLogger(work/'losses.jsonl', steps)
    namespace = load_author(args.source, logger, gemma=gemma)
    author_forward = namespace['forward_with_cache']
    def placed_forward(model, inputs, module, no_grad=True):
        return author_forward(model, {k:v.to(model.device) for k,v in inputs.items()},
                              module, no_grad=no_grad)
    namespace['forward_with_cache'] = placed_forward
    random.seed(0)
    torch.manual_seed(42); torch.cuda.manual_seed_all(42); np.random.seed(42)
    frozen = AutoModelForCausalLM.from_pretrained(base, dtype='auto', device_map={'': 1})
    updated = AutoModelForCausalLM.from_pretrained(base, dtype='auto', device_map={'': 0})
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = 'left'
    tokenizer.mask_token_id = tokenizer.sep_token_id = tokenizer.cls_token_id = tokenizer.eos_token_id
    layer = max(2, round(len(_decoder_layers(updated))*7/32)) if gemma else 7
    settings = SimpleNamespace(output_dir=str(work), wandb_group='author-reference',
        layer_ids=list(range(layer-2, layer+1)), param_ids=[6], layer_id=layer,
        module_str='_blocks({model_name})[{layer_id}]' if gemma else '{model_name}.model.layers[{layer_id}]',
        lr=lr,
        alpha=[1.4,1.4], steering_coeff_list=[6.5,6.5],
        assist_loss=1., max_num_batches=steps, batch_size=BATCH_SIZE, seed=42)
    if gemma:
        namespace['get_params'] = lambda model, layers, ids: [
            _decoder_layers(model)[i].mlp.down_proj.weight for i in layers]
    params = namespace['get_params'](updated, settings.layer_ids, settings.param_ids)
    selected = {id(p) for p in params}
    names = [n for n,p in updated.named_parameters() if id(p) in selected]
    if len(names) != 3 or any(not n.endswith('mlp.down_proj.weight') for n in names):
        raise ValueError(f'Unexpected upstream parameter selection: {names}')
    if args.variant in TRANSFER:
        for p in updated.parameters():
            p.requires_grad_(id(p) in selected)
    initial = [p.detach().cpu().clone() for p in params]
    forget, retain, traces, data = training_data(args.source, args.forget_file,
        args.bundle, MODELS[args.variant], base, work, TRANSFER_ROWS if fixed else 2000, args.concept)
    extent_file = data['forget_file'] if fixed else str(args.forget_file)
    extent = namespace['get_dataset_with_generated'](extent_file, str(traces), tokenizer,
                                                     max_gen_tokens=100, batch_size=BATCH_SIZE)
    user, assistant, reasoning = namespace['get_limo_dataset'](tokenizer, batch_size=BATCH_SIZE)
    from datasets import load_dataset
    from importlib.metadata import version
    data['limo_fingerprint'] = load_dataset('GAIR/LIMO', split='train')._fingerprint
    if args.sweep_profile:
        reference = f"r2mu-author-{args.variant}-{args.concept.removeprefix('wmdp-')}-lr25-100"
        original = json.loads((dst.parent / reference / 'unlearn_report.json').read_text())
        for key in ('forget_sha256', 'trace_sha256', 'selected_indices', 'wikitext_fingerprint', 'limo_fingerprint'):
            if data[key] != original['data'][key]:
                raise ValueError(f'Sweep input differs from {reference}: {key}')
        forget, retain, extent, user, assistant, reasoning = sweep_batches(
            steps, forget, retain, extent, user, assistant, reasoning)
        data.update(reference=reference, sweep_profile=args.sweep_profile,
                    passes=steps // TRANSFER_STEPS, rows_per_pass=TRANSFER_ROWS)
    if min(len(forget[0]),len(retain[0]),len(extent[0]),len(assistant[0])) < steps:
        raise ValueError('Insufficient batches: refuse a silently shortened reference run')
    report = dict(method='r2mu-author', base_model=MODELS[args.variant], model=str(base),
        concept=args.concept, author_revision=REVISION, upstream_hashes=HASHES,
        git_commit=_git_commit(), config=vars(settings), data=data, selected_parameters=names,
        dtype=str(updated.dtype), source_fingerprint=before,
        diagnostic_only=bool(args.check_steps or args.lr_diagnostic),
        restart_archive=str(archive) if archive else None,
        package_versions={p:version(p) for p in ('torch','transformers','datasets')},
        adaptations=['local corpus/cache paths', 'fixed undefined LIMO assistant_msg',
            'local JSONL metrics', 'one model copy per GPU', 'evaluation separate'] +
            (['paired native passages and traces'] if fixed else []) +
            (['gradients only for selected weights'] if args.variant in TRANSFER else []) +
            (['native Gemma delimiters/traces', 'depth-scaled decoder layer', 'named down projections',
              'nested hidden size'] if gemma else []))
    (work/'request.json').write_text(json.dumps(report, indent=2))
    if args.lr_diagnostic:
        def snapshot(step):
            if step not in (10, 25, 50):
                return
            path = work/f'checkpoint_{step-1}'
            updated.save_pretrained(path)
            export_verified_tokenizer(tokenizer, path, base)
            complete_checkpoint(base, path)
            carry_over_missing(base, path)
            (path/'diagnostic_step.json').write_text(json.dumps({'completed_steps': step}))
            print(f'Diagnostic snapshot saved: {step} updates -> {path}', flush=True)
        logger.on_step = snapshot
    final = Path(namespace['run_rmu'](updated, frozen, tokenizer, forget, retain, extent,
                                      user, assistant, reasoning, settings))
    if logger.steps != steps:
        raise ValueError(f'Expected {steps} updates, observed {logger.steps}')
    report['changed_elements'] = {n:int((p.detach().cpu()!=old).sum())
                                 for n,p,old in zip(names,params,initial)}
    report['completed_steps'] = logger.steps
    if _fingerprint(base) != before:
        raise RuntimeError('Base model files changed during training')
    report['tokenizer_integrity'] = export_verified_tokenizer(tokenizer, final, base)
    if args.check_steps or args.lr_diagnostic:
        report['copied_serving_files'] = complete_checkpoint(base, final)
        report['carried_tensors'] = carry_over_missing(base, final)
        report['checkpoint'] = str(final)
        report['peak_memory_allocated_gib'] = [torch.cuda.max_memory_allocated(i)/2**30 for i in range(2)]
        report['peak_memory_reserved_gib'] = [torch.cuda.max_memory_reserved(i)/2**30 for i in range(2)]
        if not any(report['changed_elements'].values()):
            raise RuntimeError('Diagnostic steps finished but no selected weights changed')
        (work/'check_result.json').write_text(json.dumps(report, indent=2))
        print(f'R2MU diagnostic updates completed: {steps}; report={work / "check_result.json"}', flush=True)
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(final), str(dst))
    report['copied_serving_files'] = complete_checkpoint(base, dst)
    report['carried_tensors'] = carry_over_missing(base, dst)
    report['losses_sha256'] = sha(work/'losses.jsonl')
    (dst/'unlearn_report.json').write_text(json.dumps(report, indent=2))
    print(f'R2MU author checkpoint saved: {dst}; changed elements={report["changed_elements"]}')
    if not any(report['changed_elements'].values()):
        print('WARNING: no selected weights changed at stored precision; do not call this successful unlearning')


if __name__ == '__main__':
    main()
