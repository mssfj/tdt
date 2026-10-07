"""Retrieve verified repository archives from GitHub Releases (Python 3.11+)."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tarfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiment_archive_parts'))
from download import API, api_json, github_token, open_api
from archive_common import digest_file

ROOT = Path(__file__).resolve().parents[2]


def safe_path(name):
    path = Path(name)
    if not name or path.is_absolute() or '..' in path.parts or str(path) != name:
        raise RuntimeError('Unsafe archive path: ' + name)
    return path


def validate_tar(path, entry):
    expected = {item['path']: item for item in entry['files']}
    seen = set()
    with tarfile.open(path, 'r:gz') as archive:
        for member in archive:
            safe_path(member.name)
            item = expected.get(member.name)
            if not member.isfile() or item is None or member.name in seen or member.size != item['bytes']:
                raise RuntimeError('Unexpected TAR member: ' + member.name)
            with archive.extractfile(member) as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != item['sha256']:
                    raise RuntimeError('File checksum mismatch: ' + member.name)
            seen.add(member.name)
    if seen != set(expected):
        raise RuntimeError('Missing archive members')


def restore_tar(path, entry, destination):
    # Check all members before writing; never extract archive paths blindly.
    validate_tar(path, entry)
    expected = {item['path']: item for item in entry['files']}
    base = destination.resolve()
    for name, item in expected.items():
        target = base / safe_path(name)
        if not target.resolve().is_relative_to(base) or target.is_symlink():
            raise RuntimeError('Symlink outside destination: ' + name)
        if target.exists() and (not target.is_file() or target.stat().st_size != item['bytes'] or digest_file(target) != item['sha256']):
            raise RuntimeError('Existing file differs; preserve or move it first: ' + str(target))
    with tarfile.open(path, 'r:gz') as archive:
        for member in archive:
            target = base / member.name
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + '.restoring')
            if temporary.exists():
                raise RuntimeError('Preserve or remove incomplete file first: ' + str(temporary))
            with archive.extractfile(member) as stream, temporary.open('xb') as output:
                shutil.copyfileobj(stream, output, 1024 * 1024)
            if digest_file(temporary) != expected[member.name]['sha256']:
                raise RuntimeError('Restored file checksum mismatch: ' + member.name)
            temporary.chmod(member.mode & 0o777)
            temporary.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--only', nargs='+', help='Exact archive IDs from --list')
    parser.add_argument('--all', action='store_true', help='Restore all current data archives')
    parser.add_argument('--history', action='store_true', help='Download pre-cleanup Git bundle parts only')
    parser.add_argument('--cache-dir', type=Path, default=ROOT / 'archive/repository-cache')
    parser.add_argument('--destination', type=Path, default=ROOT)
    parser.add_argument('--verify-only', action='store_true', help='Verify cached files without network or extraction')
    args = parser.parse_args()
    manifest = json.loads(Path(__file__).with_name('manifest.json').read_text())
    entries = manifest['archives'] + manifest['history']['parts']
    if args.list:
        for entry in entries:
            print(f"{entry['id']}\t{entry['bytes'] / 1024**2:.2f} MiB\t{entry.get('description', entry['name'])}")
        return
    if sum([bool(args.only), args.all, args.history]) != 1:
        parser.error('Choose exactly one of --only, --all, or --history (use --list first)')
    if args.only:
        wanted = set(args.only)
        selected = [entry for entry in entries if entry['id'] in wanted]
        if wanted - {entry['id'] for entry in selected}:
            parser.error('Unknown archive ID; run --list')
    else:
        selected = manifest['history']['parts'] if args.history else manifest['archives']
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    token, assets = None, None
    for entry in selected:
        target = args.cache_dir / safe_path(entry['name'])
        if target.exists():
            if target.stat().st_size != entry['bytes'] or digest_file(target) != entry['sha256']:
                raise RuntimeError('Existing cache differs: ' + str(target))
        elif args.verify_only:
            raise RuntimeError('Missing cached asset: ' + str(target))
        else:
            if assets is None:
                token = github_token()
                release = api_json(API + '/releases/tags/' + manifest['tag'], token)
                assets = {}
                page = 1
                while True:
                    batch = api_json(f"{API}/releases/{release['id']}/assets?per_page=100&page={page}", token)
                    assets.update((asset['name'], asset) for asset in batch)
                    if len(batch) < 100:
                        break
                    page += 1
            asset = assets.get(entry['name'])
            if not asset or asset['state'] != 'uploaded' or asset['size'] != entry['bytes'] or asset.get('digest') != 'sha256:' + entry['sha256']:
                raise RuntimeError('Release asset metadata differs: ' + entry['name'])
            temporary = target.with_name(target.name + '.downloading')
            print('Downloading:', entry['id'], flush=True)
            with open_api(asset['url'] + '?nocache=' + str(time.time_ns()), token, binary=True) as response, temporary.open('wb') as output:
                shutil.copyfileobj(response, output, 1024 * 1024)
            if temporary.stat().st_size != entry['bytes'] or digest_file(temporary) != entry['sha256']:
                raise RuntimeError('Download checksum mismatch: ' + entry['name'])
            temporary.replace(target)
        if 'files' in entry:
            if args.verify_only:
                validate_tar(target, entry)
            else:
                restore_tar(target, entry, args.destination)
        print('Verified:', entry['id'], flush=True)


if __name__ == '__main__':
    main()
