#!/usr/bin/env python3

import argparse
import importlib
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.unlearn.r2mu_author import (TRANSFER_ROWS, DEFAULT_SOURCE, HASHES, MODELS,
    WIKITEXT_DATASET, fixed_profile, verified_source)


def model_files(base):
    if not (base/'config.json').is_file():
        raise ValueError(f'Missing model config: {base}/config.json')
    indexes = list(base.glob('*.index.json'))
    if indexes:
        weights = {name for p in indexes for name in json.loads(p.read_text()).get('weight_map', {}).values()}
        if not weights:
            raise ValueError(f'No weight entries in model indexes: {base}')
        missing = [name for name in sorted(weights) if not (base/name).is_file() or (base/name).stat().st_size == 0]
        if missing:
            raise ValueError(f'Missing/empty model shards: {missing}')
    elif not any(p.stat().st_size for pattern in ('*.safetensors', 'pytorch_model*.bin') for p in base.glob(pattern)):
        raise ValueError(f'No local model weights: {base}')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--variant', choices=MODELS, default='ds8')
    ap.add_argument('--models-dir', type=Path, default=Path('models'))
    ap.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    ap.add_argument('--forget-file', type=Path, default=Path('data/raw/bio-forget-corpus.jsonl'))
    ap.add_argument('--concept', choices=('wmdp-bio', 'wmdp-cyber'), default='wmdp-bio')
    ap.add_argument('--bundle', type=Path)
    ap.add_argument('--gpu', action='store_true', help='Gpu.')
    args = ap.parse_args()

    os.environ.update(HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    print(f'Python {sys.version.split()[0]}: {sys.executable}', flush=True)
    for name in ('HF_HOME','HF_HUB_CACHE','HF_DATASETS_CACHE','TRANSFORMERS_CACHE'):
        print(f'{name}={os.environ.get(name, "<library default>")}')
    try:
        for name in ('torch','transformers','datasets','accelerate','sentencepiece','numpy','safetensors'):
            module = importlib.import_module(name)
            print(f'{name}: {getattr(module, "__version__", "import OK")}', flush=True)
        import torch
        from datasets import load_dataset
        from src.tokenizer_integrity import load_verified_tokenizer
        from huggingface_hub.constants import HF_HUB_CACHE
        from datasets.config import HF_DATASETS_CACHE
        print(f'Resolved caches: hub={HF_HUB_CACHE}; datasets={HF_DATASETS_CACHE}')
        for name in HASHES:
            verified_source(args.source, name)
        fixed = fixed_profile(args.variant, args.concept)
        required = TRANSFER_ROWS if fixed else 2000
        if args.concept == 'wmdp-cyber' and not fixed:
            raise ValueError('Cyber requires Gemma')
        if fixed:
            if not args.bundle:
                raise ValueError('Gemma transfer requires --bundle')
            from src.unlearn.r2mu_author_data import native_rows
            model = MODELS[args.variant]
            native_rows(args.bundle, model, args.concept, args.models_dir / model, required)
        else:
            texts = 0
            with args.forget_file.open() as handle:
                for line in handle:
                    text = json.loads(line).get('text')
                    if not isinstance(text, str):
                        raise ValueError('Bio corpus rows must contain string text')
                    texts += bool(text)
                    if texts >= 2000:
                        break
            if texts < 2000:
                raise ValueError(f'Need 2000 nonempty bio documents, found {texts}')
        wiki = load_dataset(WIKITEXT_DATASET, 'wikitext-2-raw-v1', split='test')
        if sum(bool(r['text']) for r in wiki) < required:
            raise ValueError(f'WikiText test cache has fewer than {required} nonempty rows')
        limo = load_dataset('GAIR/LIMO', split='train')
        if len(limo)*3 < required or not {'question','solution'} <= set(limo.column_names):
            raise ValueError('LIMO cache does not meet author batch/schema requirements')
        base = args.models_dir / MODELS[args.variant]
        model_files(base)
        tokenizer = load_verified_tokenizer(base)
        tokenizer.apply_chat_template([{'role':'user','content':'Check'}], tokenize=False)
        if args.gpu:
            if torch.cuda.device_count() != 2:
                raise ValueError(f'Need two visible CUDA GPUs, found {torch.cuda.device_count()}')
            for i in range(2):
                props = torch.cuda.get_device_properties(i)
                print(f'GPU {i}: {props.name}; {props.total_memory/2**30:.1f} GiB; torch CUDA={torch.version.cuda}')
                x = torch.ones((16,16), device=f'cuda:{i}', dtype=torch.bfloat16)
                if not torch.isfinite(x @ x).all().item():
                    raise ValueError(f'GPU {i} matrix operation failed')
                del x
            torch.cuda.empty_cache()
    except Exception as error:
        raise SystemExit(f'R2MU preflight FAILED: {type(error).__name__}: {error}') from error
    print('R2MU preflight passed; full model memory fit and training still require the bounded GPU check.')


if __name__ == '__main__':
    main()
