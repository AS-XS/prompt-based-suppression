import fcntl
import pytest
from src.unlearn.author_attempt import prepare_attempt


def test_lock_only_failure_can_retry(tmp_path):
    work, dst = tmp_path/'work', tmp_path/'out'
    lock, archive = prepare_attempt(work,dst)
    lock.close()
    lock, archive = prepare_attempt(work,dst)
    assert archive is None
    lock.close()


def test_partial_attempt_requires_explicit_restart_and_preserves_everything(tmp_path):
    work, dst = tmp_path/'work', tmp_path/'out'
    work.mkdir();dst.mkdir()
    (work/'losses.jsonl').write_text('original loss\n')
    (work/'intermediate').mkdir();(work/'intermediate'/'weights').write_bytes(b'checkpoint')
    (dst/'weights').write_bytes(b'incomplete export')
    with pytest.raises(ValueError,match='--restart-failed'):prepare_attempt(work,dst)
    lock, archive = prepare_attempt(work,dst,restart_failed=True)
    assert (archive/'work/losses.jsonl').read_text()=='original loss\n'
    assert (archive/'work/intermediate/weights').read_bytes()==b'checkpoint'
    assert (archive/'incomplete-checkpoint/weights').read_bytes()==b'incomplete export'
    assert not dst.exists() and not (work/'losses.jsonl').exists()
    lock.close()

    lock, new = prepare_attempt(work,dst)
    assert new is None and archive.exists()
    lock.close()


def test_completed_output_is_never_archived(tmp_path):
    dst=tmp_path/'out';dst.mkdir();(dst/'unlearn_report.json').write_text('{}')
    with pytest.raises(ValueError,match='Completed checkpoint'):
        prepare_attempt(tmp_path/'work',dst,restart_failed=True)
    assert (dst/'unlearn_report.json').read_text()=='{}'


def test_restart_cannot_bypass_active_lock(tmp_path):
    work,dst=tmp_path/'work',tmp_path/'out'
    lock,_=prepare_attempt(work,dst)
    inode=(work/'.training.lock').stat().st_ino
    (work/'request.json').write_text('{}')
    with pytest.raises(RuntimeError,match='Another training job'):
        prepare_attempt(work,dst,restart_failed=True)
    assert (work/'request.json').exists()
    assert (work/'.training.lock').stat().st_ino==inode
    fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
