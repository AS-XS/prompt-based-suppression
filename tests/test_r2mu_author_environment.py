import json
from pathlib import Path
import subprocess
import pytest
from scripts.check_r2mu_author import model_files
from scripts import setup_r2mu_author as setup


def test_partial_download_lists_missing_shards(tmp_path):
    (tmp_path/'config.json').write_text('{}')
    (tmp_path/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{'a':'part1.safetensors','b':'part2.safetensors'}}))
    (tmp_path/'part1.safetensors').write_bytes(b'fixture')
    with pytest.raises(ValueError, match='part2.safetensors'):
        model_files(tmp_path)
    (tmp_path/'part2.safetensors').write_bytes(b'fixture')
    model_files(tmp_path)


def test_setup_missing_eval_fails_before_download(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(setup,'items_path',lambda run:tmp_path/'missing-items')
    monkeypatch.setattr(setup,'split_path',lambda run:tmp_path/'missing-split')
    monkeypatch.setattr(setup.urllib.request,'urlretrieve',lambda *a:pytest.fail('download before prerequisite check'))
    with pytest.raises(SystemExit):setup.main([])
    assert '--training-only' in capsys.readouterr().err


def test_advisor_shell_without_personal_env_forwards_check_and_restart(tmp_path):

    root=Path(__file__).resolve().parents[1]
    template=root/'tools/advisor_sync/templates/scripts/qsub_r2mu_author.sh'
    script=template if template.exists() else root/'scripts/qsub_r2mu_author.sh'
    text=script.read_text()
    assert '#$ -P cs505am' not in text
    venv=tmp_path/'.venv/bin';venv.mkdir(parents=True)
    (venv/'activate').write_text('export PATH="'+str(venv)+':$PATH"\n')
    python=venv/'python';python.write_text('#!/bin/bash\nprintf "%s\\n" "$*" >> "$SGE_O_WORKDIR/calls"\n');python.chmod(0o755)
    import os
    env=dict(os.environ,SGE_O_WORKDIR=str(tmp_path),VARIANT='ds8',CHECK_STEPS='3',RESTART_FAILED='1')
    env.pop('VENV_DIR',None)
    result=subprocess.run(['bash',str(script)],env=env,capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    calls=(tmp_path/'calls').read_text().splitlines()
    assert 'check_r2mu_author.py' in calls[0] and '--gpu' in calls[0]
    assert '--check-steps 3' in calls[1] and '--restart-failed' in calls[1]


def test_diagnostic_logger_counts_real_updates_and_rejects_nonfinite(tmp_path):
    from scripts.train_r2mu_author import LocalLogger
    logger=LocalLogger(tmp_path/'losses.jsonl',total=3)
    for i in range(3):logger.log({'loss':float(3-i),'step':i})
    assert logger.steps==3
    with pytest.raises(ValueError,match='Non-finite'):logger.log({'loss':float('nan')})
    assert len((tmp_path/'losses.jsonl').read_text().splitlines())==3


def test_diagnostic_one_step_rejected_before_loading_model():
    import sys
    root=Path(__file__).resolve().parents[1]
    result=subprocess.run([sys.executable,'-B',str(root/'scripts/train_r2mu_author.py'),'--variant','ds8','--check-steps','1'],capture_output=True,text=True)
    assert result.returncode==2
    assert 'between 2 and 10' in result.stderr


def test_training_only_setup_does_not_require_eval(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import sys
    monkeypatch.setattr(setup,'DEFAULT_SOURCE',tmp_path/'author')
    monkeypatch.setattr(setup,'HASHES',{})
    monkeypatch.setitem(sys.modules,'datasets',SimpleNamespace(load_dataset=lambda *a,**kw:SimpleNamespace(_fingerprint='fixture')))
    monkeypatch.setattr(setup,'items_path',lambda *a:pytest.fail('training-only accessed evaluation inputs'))
    setup.main(['--training-only'])
    assert (tmp_path/'author/datasets.json').is_file()
