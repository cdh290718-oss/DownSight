"""Verify and run the frozen Golden D v10h release."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / 'configs/golden_d.2d-v10h.json'
METHOD = 'golden-d-2d-v10h'


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check_release():
    release = read(MANIFEST)
    if release['method_id'] != METHOD:
        raise SystemExit('unexpected method ID')
    pinned = {item['path']: item['sha256'] for item in release['locked_files']}
    for path, expected in pinned.items():
        if digest(ROOT / path) != expected:
            raise SystemExit('SHA-256 mismatch: ' + path)
    parent = read(ROOT / release['parent_manifest'])
    if parent['method_id'] != 'golden-d-2d-v9h' or parent['implementation'] != release['implementation']:
        raise SystemExit('unexpected parent implementation')
    check = ROOT / release['parent_checker']
    subprocess.run([sys.executable, '-B', str(check)], cwd=ROOT, check=True)
    print(f'{METHOD} verified {len(pinned)} release file pins', flush=True)
    return release


def check_receipt(path, release):
    receipt = read(path)
    parent_receipt = path.with_name('receipt.json')
    expected = read(parent_receipt)
    version_binding = {
        'method': METHOD,
        'release_manifest_sha256': digest(MANIFEST),
        'parent_receipt_sha256': digest(parent_receipt),
        'selector_sha256': digest(ROOT / release['implementation']),
        'frame': expected['frame'],
        'status': expected['status'],
        'pose_sha256': expected['v9h_sha256'],
    }
    if receipt != version_binding:
        raise SystemExit('v10h replay receipt mismatch')
    check = ROOT / release['parent_checker']
    subprocess.run([sys.executable, '-B', str(check), str(parent_receipt)], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    check = commands.add_parser('check', help='verify file pins and optionally a reference frame')
    check.add_argument('receipt', type=Path, nargs='?')
    replay = commands.add_parser('replay', help='replay a frame from the Video 003 archive')
    replay.add_argument('frame', type=int, choices=range(290), metavar='FRAME')
    rw100 = commands.add_parser('rw100', help='replay the archived UnrealEgo-RW100')
    rw100.add_argument('directory', type=Path)
    rw100.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()
    release = check_release()
    if args.command == 'check':
        if args.receipt is not None:
            check_receipt(args.receipt, release)
        return

    launcher = ['bash', str(ROOT / release['parent_launcher'])]
    if args.command == 'rw100':
        subprocess.run([*launcher, 'rw100', str(args.directory), '--workers', str(args.workers)],
                       cwd=ROOT, check=True)
        return

    result = subprocess.run([*launcher, 'replay', str(args.frame)], cwd=ROOT, check=True,
                            stdout=subprocess.PIPE, text=True)
    lines = result.stdout.strip().splitlines()
    for line in lines[:-1]:
        print(line)
    path = ROOT / lines[-1]
    parent = read(path)
    if parent['method'] != 'golden-d-2d-v9h' or parent['frame'] != f'v003_f{args.frame:04}':
        raise SystemExit('unexpected replay receipt')
    if digest(path.with_name('v9h.npy')) != parent['v9h_sha256']:
        raise SystemExit('replay pose artifact mismatch')
    receipt = {
        'method': METHOD,
        'release_manifest_sha256': digest(MANIFEST),
        'parent_receipt_sha256': digest(path),
        'selector_sha256': digest(ROOT / release['implementation']),
        'frame': parent['frame'],
        'status': parent['status'],
        'pose_sha256': parent['v9h_sha256'],
    }
    artifact = path.with_name('receipt_v10h.json')
    with artifact.open('x') as stream:
        stream.write(json.dumps(receipt, indent=2) + '\n')
    print(artifact.relative_to(ROOT))


if __name__ == '__main__':
    main()
