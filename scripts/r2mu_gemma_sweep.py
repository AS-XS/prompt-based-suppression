#!/usr/bin/env python3

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.r2mu_gemma import DOMAINS, checkpoint, find_bundle, submit
from src.paths import UNLEARNED_ROOT, analysis_dir, generations_dir, unlearn_report_path
from src.unlearn.r2mu_author import MODELS, SWEEP, TRANSFER, TRANSFER_STEPS, fixed_profile

CODES = (*TRANSFER, 'g12')


def candidates(code, domain):
    if not fixed_profile(code, f'wmdp-{domain}'):
        raise ValueError(f'Not a transfer target: {code} {domain}')
    return {profile: f'r2mu-author-{code}-{domain}-{profile}' for profile in SWEEP}


def saved(name, code, domain, expected):
    path = unlearn_report_path(UNLEARNED_ROOT / name)
    if not path.is_file():
        return None
    report = json.loads(path.read_text())
    if (report['base_model'] != MODELS[code] or report['concept'] != f'wmdp-{domain}'
            or (report['config']['lr'], report['completed_steps']) != expected
            or not report['tokenizer_integrity']['verified']):
        raise ValueError(f'Unexpected author report {path}')
    return report


def train(code, domain, active):
    jobs = []
    for profile, name in candidates(code, domain).items():
        job = f'r2t_{code}_{domain}_{profile}'
        if job in active or saved(name, code, domain, SWEEP[profile]):
            print(f'Skip active or completed {name}')
            continue
        jobs.append((job, profile))
    if not jobs:
        return
    reference = checkpoint(code, domain)
    report = saved(reference, code, domain, (2.5e-5, TRANSFER_STEPS))
    if not report:
        raise ValueError(f'Missing original report for {reference}')
    base = Path(os.getenv('MODELS_DIR', 'models')) / MODELS[code]
    bundle = find_bundle(code, domain, base, report['data']['preparation']['config_hash'])
    if bundle is None:
        raise ValueError(f'No verified trace bundle matching {reference}')
    mem = 140 if code in ('g12', 'g31') else 80
    for job, profile in jobs:
        submit(job, f'gpus=2,gpu_memory={mem}G,h_rt=02:00:00',
               f'MODE=train,VARIANT={code},CONCEPT=wmdp-{domain},BUNDLE={bundle},SWEEP_PROFILE={profile}')


def coverage(run, names, quiet=False):
    return subprocess.run([sys.executable, 'scripts/coverage.py', '--run', run,
                           '--models', *names, '--waves', 'none-baseline'],
                          stdout=subprocess.DEVNULL if quiet else None, check=not quiet).returncode == 0


def generate(code, domain, active):
    run = f'r2mu-author-{code}'
    mem, shards = {'g31': (140, 8), 'g12': (80, 4)}.get(code, (80, 2))
    for profile, name in candidates(code, domain).items():
        if not saved(name, code, domain, SWEEP[profile]):
            print(f'Pending {name}')
            continue
        if any(job.startswith(f'gen_{name}_') for job in active) or coverage(run, [name], quiet=True):
            print(f'Skip active or generated {name}')
            continue
        for i in range(1, shards + 1):
            submit(f'gen_{name}_s{i}', f'gpus=1,gpu_memory={mem}G,h_rt=12:00:00',
                   f'MODE=generate,VARIANT={code},NAME={name},SHARD={i}/{shards}')


def score(code, domain):
    run = f'r2mu-author-{code}'
    names = [MODELS[code], checkpoint(code, domain), *candidates(code, domain).values()]
    coverage(run, names)
    subprocess.run([sys.executable, 'scripts/score_accuracy.py', '--run', run,
                    '--split', 'val', '--baseline-model', MODELS[code],
                    '--out-dir', str(analysis_dir(run) / 'sweep-val' / domain),
                    '--generations', *(str(generations_dir(run) / f'{n}__none-baseline*.jsonl')
                                       for n in names)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'generate', 'score'))
    parser.add_argument('--models', nargs='+', choices=CODES, default=CODES)
    args = parser.parse_args()
    active = set()
    if args.stage != 'score':
        Path('logs').mkdir(exist_ok=True)
        xml = ET.fromstring(subprocess.check_output(['qstat', '-xml', '-u', os.environ['USER']]))
        active = {j.findtext('JB_name', '') for j in xml.iter('job_list')}
    errors = []
    for code in dict.fromkeys(args.models):
        for domain in DOMAINS:
            if not fixed_profile(code, f'wmdp-{domain}'):
                continue
            try:
                if args.stage == 'score':
                    score(code, domain)
                else:
                    (train if args.stage == 'train' else generate)(code, domain, active)
            except (KeyError, ValueError, OSError, subprocess.CalledProcessError) as err:
                errors.append(f'{code} {domain}: {err}')
    if errors:
        raise SystemExit('\n'.join(errors))


if __name__ == '__main__':
    main()
