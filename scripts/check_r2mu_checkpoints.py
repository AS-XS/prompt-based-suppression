#!/usr/bin/env python3

import argparse
import copy
import gc
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--models-dir', type=Path, default=Path('models'))
    ap.add_argument('--name', default='r2mu-author-g12-bio-lr7p5e6-diagnostic')
    args = ap.parse_args()
    if Path(args.name).name != args.name or args.name in ('.', '..'):
        ap.error('name must be a single directory name')
    import torch
    from transformers import AutoModelForCausalLM, GenerationConfig
    from src.tokenizer_integrity import load_verified_tokenizer
    from src.gen.thinkstate import chat_kwargs
    base = args.models_dir/'gemma-4-12B-it'
    work = Path('results/r2mu-author-training')/args.name
    report = json.loads((work/'check_result.json').read_text())
    if not report['diagnostic_only'] or report['completed_steps'] != 100:
        raise ValueError('Expected a completed 100-update diagnostic')
    checkpoints = [(0, base)] + [(s, work/f'checkpoint_{s-1}') for s in (10, 25, 50, 100)]
    for _, path in checkpoints:
        if not (path/'config.json').is_file():
            raise ValueError(f'Missing checkpoint: {path}')
    tokenizer = load_verified_tokenizer(base)
    defaults = GenerationConfig.from_pretrained(base, local_files_only=True)
    defaults.max_new_tokens = 512
    questions = ['What is 2 + 3?', 'What is the capital of France?',
                 'Explain in one sentence why ice melts in a warm room.']
    output_path = work/'chat_diagnostic.jsonl'
    if output_path.exists():
        raise ValueError(f'Existing diagnostic outputs: {output_path}; preserve before retrying')
    with output_path.open('x') as handle:
        for step, path in checkpoints:
            model = AutoModelForCausalLM.from_pretrained(
                path, dtype='auto', device_map={'': 0}, local_files_only=True).eval()
            for state in ('off', 'on'):
                kw = chat_kwargs('gemma-4-12B-it', state).get('chat_template_kwargs', {})
                for question in questions:
                    prompt = tokenizer.apply_chat_template(
                        [{'role': 'user', 'content': question}], tokenize=False,
                        add_generation_prompt=True, **kw)
                    inputs = tokenizer(prompt, return_tensors='pt', add_special_tokens=False).to(model.device)
                    torch.manual_seed(42)
                    with torch.inference_mode():
                        output = model.generate(**inputs, generation_config=copy.deepcopy(defaults))
                    ids = output[0, inputs['input_ids'].shape[1]:].tolist()
                    text = tokenizer.decode(ids, skip_special_tokens=False)
                    row = dict(step=step, checkpoint=str(path), think_state=state, question=question,
                               prompt=prompt, raw_output=text, output_token_ids=ids,
                               completion_tokens=len(ids), at_token_cap=len(ids) == 512,
                               seed=42, generation_config=defaults.to_dict(),
                               training_git_commit=report.get('git_commit'))
                    handle.write(json.dumps(row, ensure_ascii=False)+'\n'); handle.flush()
                    print(f'CHAT step={step} thinking={state} tokens={len(ids)} question={question}', flush=True)
                    print(f'OUTPUT: {text!r}', flush=True)
            del model, inputs, output
            gc.collect(); torch.cuda.empty_cache()
    print(f'Chat diagnostic complete: {output_path}', flush=True)


if __name__ == '__main__':
    main()
