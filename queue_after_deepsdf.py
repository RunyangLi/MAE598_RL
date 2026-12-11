"""Run fixed-robot PPO tasks only after the existing DeepSDF queue completes.

This supervisor uses the standard library only and creates no CUDA context.
Each PPO process gets one physical GPU; the existing DeepSDF job is untouched.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time


ROOT = Path(__file__).resolve().parent


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prerequisites(plan):
    """Require successful training and its already-requested CPU result export."""
    watched = plan['wait_for']
    try:
        queue = read(watched['queue_status'])
        finalization = read(watched['finalization_status'])
    except (FileNotFoundError, json.JSONDecodeError) as error:
        return False, {'reason': 'waiting_for_status_files', 'detail': str(error)}
    if queue.get('supervisor_pid') != watched['expected_queue_pid']:
        raise RuntimeError('DeepSDF queue identity differs from the explicitly watched job')
    if finalization.get('worker_pid') != watched['expected_finalizer_pid']:
        raise RuntimeError('DeepSDF finalizer identity differs from the explicitly watched job')
    if queue.get('stage') in ('failed', 'stopped') or finalization.get('stage') in ('failed', 'stopped'):
        raise RuntimeError('DeepSDF did not finish successfully; no PPO task was started')
    if queue.get('stage') != 'completed' or finalization.get('stage') != 'complete':
        return False, {'reason': 'deepsdf_still_running', 'queue_stage': queue.get('stage'),
                       'finalization_stage': finalization.get('stage'),
                       'tasks': [{'name': row['name'], 'stage': row['stage'],
                                  'epoch': row.get('last_completed_epoch')} for row in queue.get('tasks', [])]}
    for folder in watched['runs']:
        run = Path(folder)
        summary = read(run / 'run_summary.json')
        if not (summary.get('completed_configured_run') is True
                and summary.get('epochs_completed') == 1000
                and summary.get('configured_epochs') == 1000 and (run / 'final.pt').is_file()):
            raise RuntimeError('DeepSDF completion artifacts disagree: ' + str(run))
        if finalization.get('runs', {}).get(run.name, {}).get('state') != 'complete':
            raise RuntimeError('DeepSDF fixed-test export has not completed: ' + str(run))
        with (run / '.train.lock').open('r') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False, {'reason': 'deepsdf_trainer_still_holds_lock', 'run': str(run)}
            fcntl.flock(lock, fcntl.LOCK_UN)
    return True, {'reason': 'deepsdf_training_and_fixed_test_export_complete'}


def gpu_processes():
    result = subprocess.run(
        ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name', '--format=csv,noheader,nounits'],
        check=True, capture_output=True, text=True, timeout=15)
    processes = {}
    desktop = {'gnome-remote-desktop-daemon', 'gnome-shell', 'Xorg', 'Xwayland'}
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(',', 2)]
        if len(parts) != 3:
            continue
        uuid, pid, name = parts
        if Path(name).name in desktop:
            continue
        processes.setdefault(uuid, []).append({'pid': int(pid), 'process': name})
    return processes


def load_plan(path):
    plan = read(path)
    if not 1 <= plan['poll_seconds'] <= 60:
        raise ValueError('poll_seconds must be between 1 and 60')
    if len({task['name'] for task in plan['tasks']}) != len(plan['tasks']):
        raise ValueError('Duplicate task names')
    for task in plan['tasks']:
        if task['command'][0] != str(ROOT / 'run.sh') or task['command'][1] != 'train.py':
            raise ValueError('Only the existing ordinary PPO entry point is allowed')
        if not task['gpu_uuid'].startswith('GPU-'):
            raise ValueError('Each task must identify a verified physical GPU UUID')
    for path, expected in plan['source_sha256'].items():
        if sha(path) != expected:
            raise RuntimeError('Queued training source changed: ' + path)
    return plan


def verify_finished(task):
    candidates = sorted(Path(task['output_base']).glob(task['env_id'] + '/*/config.json'))
    matches = [path for path in candidates if read(path).get('status') == 'complete']
    if len(matches) != 1:
        raise RuntimeError(f"Expected one newly completed run for {task['name']}, got {len(matches)}")
    run = matches[0].parent
    config = read(matches[0])
    if config['seed'] != 42 or config['total_timesteps_requested'] != 1_000_000:
        raise RuntimeError('PPO seed/budget differs from the frozen plan')
    for name in ('best_model.zip', 'final_model.zip', 'evaluation.json', 'progress.csv',
                 'training_curve.png', 'ppo_diagnostics.png', 'transitions.h5'):
        if not (run / name).is_file():
            raise RuntimeError('Missing saved training artifact: ' + str(run / name))
    import h5py
    count = int(config['total_timesteps_actual'])
    capture = config.get('transition_data', {})
    if count < 1_000_000 or capture.get('saved_transition_count') != count or capture.get('closed') is not True:
        raise RuntimeError('Training interaction record is incomplete: ' + str(run))
    with h5py.File(run / 'transitions.h5', 'r') as handle:
        if handle.attrs.get('state') != 'closed' or int(handle.attrs['transition_count']) != count:
            raise RuntimeError('HDF5 completion metadata disagrees with training')
        if not all(dataset.shape[0] == count for dataset in handle.values()):
            raise RuntimeError('HDF5 transition fields have different lengths')
    return run


def run(plan_path, plan):
    folder = plan_path.parent
    status_path = folder / 'status.json'
    with (folder / '.queue.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if status_path.exists() and any(row.get('stage') != 'pending' for row in read(status_path).get('tasks', [])):
            raise RuntimeError('This queue already launched tasks; inspect its status rather than duplicate them')
        status = {'stage': 'waiting_for_deepsdf', 'supervisor_pid': os.getpid(), 'session_id': os.getsid(0),
                  'started_utc': now(), 'plan': str(plan_path), 'ssh_independent': not os.isatty(0),
                  'tasks': [dict(task, stage='pending') for task in plan['tasks']]}
        children = {}
        logs = {}
        stopping = False

        def stop(_signal, _frame):
            nonlocal stopping
            stopping = True

        def stop_owned_children():
            # Signal only our explicit child PIDs, never DeepSDF or a process group.
            for child, phase in children.values():
                if child.poll() is None:
                    child.send_signal(signal.SIGINT if phase == 'training' else signal.SIGTERM)
            for child, _ in children.values():
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    child.terminate()
                    try:
                        child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait(timeout=5)

        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        write(status_path, status)
        try:
            while not stopping:
                for name, (child, phase) in list(children.items()):
                    code = child.poll()
                    if code is None:
                        continue
                    row = next(row for row in status['tasks'] if row['name'] == name)
                    logs.pop(name).close()
                    del children[name]
                    if code:
                        row.update(stage='failed', phase=phase, exit_code=code, finished_utc=now())
                        continue
                    if phase == 'training':
                        try:
                            run_directory = verify_finished(row)
                        except Exception as error:
                            row.update(stage='failed', phase='artifact_validation', error=repr(error), finished_utc=now())
                            continue
                        row.update(run_directory=str(run_directory), stage='rendering')
                        command = [str(ROOT / 'run.sh'), 'replay.py', '--run-dir', str(run_directory),
                                   '--device', 'cpu', '--episodes', '1',
                                   '--gif', row['gif'], '--video', row['video']]
                        logs[name] = Path(row['log']).open('a', buffering=1)
                        environment = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONNOUSERSITE='1',
                                           OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                                           LIBGL_ALWAYS_SOFTWARE='1', MPLBACKEND='Agg')
                        environment.pop('DISPLAY', None)
                        try:
                            replay = subprocess.Popen(command, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
                                                      stdout=logs[name], stderr=subprocess.STDOUT, start_new_session=True)
                        except Exception as error:
                            logs.pop(name).close()
                            row.update(stage='failed', phase='rendering_launch', error=repr(error), finished_utc=now())
                            continue
                        children[name] = replay, 'rendering'
                        row.update(replay_command=command, replay_pid=replay.pid)
                    else:
                        if not Path(row['gif']).is_file() or not Path(row['video']).is_file():
                            row.update(stage='failed', phase='rendering_validation', error='Requested GIF/MP4 missing', finished_utc=now())
                            continue
                        row.update(stage='complete', exit_code=0, finished_utc=now())
                if all(row['stage'] in ('complete', 'failed') for row in status['tasks']):
                    status.update(stage='complete' if all(row['stage'] == 'complete' for row in status['tasks']) else 'failed',
                                  finished_utc=now())
                    write(status_path, status)
                    return 0 if status['stage'] == 'complete' else 1
                if status['stage'] == 'waiting_for_deepsdf':
                    ready, detail = prerequisites(plan)
                    status['prerequisite_check'] = detail
                    if ready:
                        status.update(stage='running', prerequisites_satisfied_utc=now())
                if status['stage'] == 'running':
                    try:
                        busy = gpu_processes()
                    except (subprocess.SubprocessError, OSError) as error:
                        status.update(gpu_query_error=repr(error), last_observed_utc=now())
                        write(status_path, status)
                        time.sleep(plan['poll_seconds'])
                        continue
                    status.pop('gpu_query_error', None)
                    reserved = {row['gpu_uuid'] for row in status['tasks'] if row['stage'] == 'training'}
                    for row in status['tasks']:
                        if row['stage'] != 'pending' or row['gpu_uuid'] in reserved or busy.get(row['gpu_uuid']):
                            continue
                        for path, expected in plan['source_sha256'].items():
                            if sha(path) != expected:
                                raise RuntimeError('Training source changed while queued: ' + path)
                        environment = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=row['gpu_uuid'],
                                           PYTHONNOUSERSITE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                                           OPENBLAS_NUM_THREADS='1', MPLBACKEND='Agg', PYTHONUNBUFFERED='1')
                        logs[row['name']] = Path(row['log']).open('a', buffering=1)
                        try:
                            child = subprocess.Popen(row['command'], cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
                                                     stdout=logs[row['name']], stderr=subprocess.STDOUT, start_new_session=True)
                        except Exception as error:
                            logs.pop(row['name']).close()
                            row.update(stage='failed', phase='training_launch', error=repr(error), finished_utc=now())
                            continue
                        children[row['name']] = child, 'training'
                        row.update(stage='training', pid=child.pid, started_utc=now())
                        reserved.add(row['gpu_uuid'])
                        print(f"{now()} started {row['name']} PID={child.pid} GPU={row['gpu_uuid']}", flush=True)
                    status['gpu_compute_processes'] = busy
                status['last_observed_utc'] = now()
                write(status_path, status)
                time.sleep(plan['poll_seconds'])
            stop_owned_children()
            status.update(stage='stopped', stopped_utc=now())
            write(status_path, status)
            return 0
        except Exception as error:
            stop_owned_children()
            status.update(stage='failed', error=repr(error), finished_utc=now())
            write(status_path, status)
            raise
        finally:
            for stream in logs.values():
                stream.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    path = args.plan.expanduser().resolve()
    plan = load_plan(path)
    if args.validate_only:
        ready, detail = prerequisites(plan)
        print(json.dumps({'valid': True, 'ready_to_start': ready, 'prerequisites': detail,
                          'tasks': [row['name'] for row in plan['tasks']], 'cuda_initialized': False}, indent=2))
        return 0
    return run(path, plan)


if __name__ == '__main__':
    raise SystemExit(main())
