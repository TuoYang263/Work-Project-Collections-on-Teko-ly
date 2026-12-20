"""Local maintenance launcher; preserves existing worker AWS configuration."""
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    if len(sys.argv) != 3 or sys.argv[1] != '--execute' or not sys.argv[2].isdigit():
        raise SystemExit('Usage: python launcher.py --execute EXPECTED_REVISION')
    root = Path.cwd()
    script = root / 'airflow_pipeline/scripts/migrate_control_volume.sh'
    if not script.is_file():
        raise SystemExit('Run from NYC-Taxi-Pipeline project root')
    worker = 'nyc-taxi-pipeline-airflow-worker-1'
    record = json.loads(subprocess.check_output(['docker', 'inspect', worker]))[0]
    if not record['State']['Running']:
        raise SystemExit('Existing worker is not running')
    old = dict(item.split('=', 1) for item in record['Config']['Env'] if '=' in item)
    env = os.environ.copy()
    required = ('AWS_ACCESS_KEY_ID', 'AWS_SECRET_ACCESS_KEY', 'AWS_SESSION_TOKEN', 'NYC_V2_RAW_BUCKET')
    for key in required:
        if not old.get(key):
            raise SystemExit(f'Existing worker missing {key}; stop before migration')
        env[key] = old[key]
    for key in ('AWS_REGION', 'AWS_DEFAULT_REGION'):
        if old.get(key):
            env[key] = old[key]
    print('Existing worker configuration inherited; credentials not printed or refreshed.', flush=True)
    subprocess.run(['bash', '-n', str(script)], check=True)
    return subprocess.run(['bash', str(script), *sys.argv[1:]], env=env).returncode


if __name__ == '__main__':
    sys.exit(main())
