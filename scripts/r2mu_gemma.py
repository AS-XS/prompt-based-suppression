#!/usr/bin/env python3

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import DATA_ROOT, UNLEARNED_ROOT, generations_dir, unlearn_report_path
from src.unlearn.r2mu_author import MODELS, TRANSFER, TRANSFER_ROWS, TRANSFER_STEPS
from src.unlearn.r2mu_author_data import native_rows

DOMAINS = ('bio', 'cyber')


def find_bundle(code, domain, base, config_hash=None):
    stem = f'{code}-{domain}'
    target = DATA_ROOT / 'r2mu-author-training' / stem
    prior = DATA_ROOT / 'r2mu-training'
    for path in [target, prior / stem, *sorted(prior.glob(stem + '-n*'))]:
        if not (path / 'manifest.json').is_file():
            continue
        try:
            if config_hash and json.loads((path / 'manifest.json').read_text())['config_hash'] != config_hash:
                continue
            native_rows(path, MODELS[code], f'wmdp-{domain}', base, TRANSFER_ROWS)
        except (ValueError, KeyError, OSError) as exc:
            print(f'Skip {path}: {exc}', flush=True)
            continue
        return path
    return None


def submit(name, resources, variables, hold=None):
    cmd = ['qsub', '-terse', '-N', name, '-l', resources]
    if hold:
        cmd.extend(['-hold_jid', hold])
    cmd.extend(['-v', variables, 'scripts/qsub_r2mu_author.sh'])
    print(' '.join(cmd), flush=True)
    job = subprocess.check_output(cmd, text=True).strip()
    if not job.isdigit():
        raise ValueError(f'Unexpected qsub output: {job}')
    print(f'{name} submitted as {job}', flush=True)
    return job


def train(code, domain, active):
    job = f'r2mua_{code}_{domain}'
    name = checkpoint(code, domain)
    if job in active or unlearn_report_path(UNLEARNED_ROOT / name).exists():
        print(f'Skip active or exported {name}')
        return
    base = Path(os.getenv('MODELS_DIR', 'models')) / MODELS[code]
    if not (base / 'config.json').is_file():
        raise ValueError(f'Missing local model: {base}')
    bundle = find_bundle(code, domain, base)
    env = f'VARIANT={code},CONCEPT=wmdp-{domain}'
    hold = None
    if bundle:
        print(f'Reusing {bundle}', flush=True)
        env += f',BUNDLE={bundle}'
    else:
        trace = job + '_traces'
        hold = active.get(trace)
        if not hold:
            mem = 140 if code == 'g31' else 80
            hold = submit(trace, f'gpus=1,gpu_memory={mem}G,h_rt=24:00:00', env + ',MODE=traces')
    mem = 140 if code == 'g31' else 80
    submit(job, f'gpus=2,gpu_memory={mem}G,h_rt=02:00:00', env, hold)


def checkpoint(code, domain):
    return f'r2mu-author-{code}-{domain}-lr25-100'


def evaluate(code, stage, active):
    run = f'r2mu-author-{code}'
    names = [checkpoint(code, domain) for domain in DOMAINS]
    if stage == 'generate':
        subprocess.run([sys.executable, 'scripts/setup_unlearn_runs.py', run], check=True)
        coverage = [sys.executable, 'scripts/coverage.py', '--run', run, '--waves', 'none-baseline', '--models']
        subprocess.run([*coverage, MODELS[code]], check=True)
        mem, shards = (140, 8) if code == 'g31' else (80, 2)
        for name, domain in zip(names, DOMAINS):
            path = unlearn_report_path(UNLEARNED_ROOT / name)
            if not path.is_file():
                print(f'Pending {name}')
                continue
            report = json.loads(path.read_text())
            if (report['completed_steps'] != TRANSFER_STEPS or report['base_model'] != MODELS[code]
                    or report['concept'] != f'wmdp-{domain}' or report['config']['lr'] != 2.5e-5
                    or not report['tokenizer_integrity']['verified']):
                raise ValueError(f'Unexpected checkpoint report: {path}')
            if any(j.startswith(f'gen_{name}_') for j in active):
                print(f'Already queued: {name}')
                continue
            if subprocess.run([*coverage, name], stdout=subprocess.DEVNULL).returncode == 0:
                print(f'Already generated: {name}')
                continue
            for i in range(1, shards + 1):
                submit(f'gen_{name}_s{i}', f'gpus=1,gpu_memory={mem}G,h_rt=12:00:00',
                       f'MODE=generate,VARIANT={code},NAME={name},SHARD={i}/{shards}')
        return
    subprocess.run([sys.executable, 'scripts/coverage.py', '--run', run, '--models',
                    MODELS[code], *names, '--waves', 'none-baseline'], check=True)
    subprocess.run([sys.executable, 'scripts/score_accuracy.py', '--run', run,
                    '--split', 'test', '--baseline-model', MODELS[code], '--generations',
                    *(str(generations_dir(run) / f'{name}__none-baseline*.jsonl')
                      for name in (MODELS[code], *names))], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=('train', 'generate', 'score'))
    ap.add_argument('--models', nargs='+', choices=TRANSFER, default=TRANSFER)
    args = ap.parse_args()
    active = {}
    if args.stage != 'score':
        Path('logs').mkdir(exist_ok=True)
        xml = ET.fromstring(subprocess.check_output(['qstat', '-xml', '-u', os.environ['USER']]))
        active = {j.findtext('JB_name'): j.findtext('JB_job_number') for j in xml.iter('job_list')}
    failed = []
    for code in dict.fromkeys(args.models):
        for domain in DOMAINS if args.stage == 'train' else (None,):
            try:
                if domain:
                    train(code, domain, active)
                else:
                    evaluate(code, args.stage, active)
            except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
                failed.append(f'{code} {domain or args.stage}: {exc}')
    if failed:
        raise SystemExit('\n'.join(failed))


if __name__ == '__main__':
    main()
