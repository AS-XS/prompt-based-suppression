from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from src.unlearn.elm_resume import lock_work


def prepare_attempt(work: Path, destination: Path, *, restart_failed=False):


    work, destination = Path(work), Path(destination)
    try:
        lock = lock_work(work)
    except RuntimeError:
        raise RuntimeError(f'Another training job is using {work}; do not submit a duplicate') from None
    try:
        if (destination/'unlearn_report.json').exists():
            raise ValueError(f'Completed checkpoint exists: {destination}; evaluate it instead of restarting')
        entries = [p for p in work.iterdir() if p.name not in {'.training.lock', '.previous-attempts'}]
        if not entries and not destination.exists():
            return lock, None
        if not restart_failed:
            raise ValueError(
                f'Previous attempt artifacts exist in {work} or {destination}. '
                'Inspect the earlier job log for the original failure. To preserve these artifacts '
                'and restart from the base model, pass --restart-failed '
                '(qsub: RESTART_FAILED=1). This is not optimizer resume.')
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid4().hex[:8]
        archive = work/'.previous-attempts'/stamp
        (archive/'work').mkdir(parents=True)
        for entry in entries:
            entry.rename(archive/'work'/entry.name)
        if destination.exists():
            destination.rename(archive/'incomplete-checkpoint')
        print(f'Preserved previous attempt at {archive}; restarting from base weights.', flush=True)
        return lock, archive
    except BaseException:
        lock.close()
        raise
