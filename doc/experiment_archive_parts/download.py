"""Download and verify experiment chunks from the private GitHub Release (Python 3.11+)."""
import argparse
import getpass
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request

from archive_common import digest_file, select_archives

ROOT = Path(__file__).resolve().parent
API = 'https://api.github.com/repos/mssfj/tdt'


class SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        if urllib.parse.urlparse(newurl).scheme != 'https':
            raise RuntimeError('Refusing a non-HTTPS download redirect')
        redirected = super().redirect_request(request, fp, code, msg, headers, newurl)
        if redirected and urllib.parse.urlparse(request.full_url).netloc != urllib.parse.urlparse(newurl).netloc:
            redirected.remove_header('Authorization')
        return redirected


OPENER = urllib.request.build_opener(SafeRedirect())


def github_token():
    for name in ('GH_TOKEN', 'GITHUB_TOKEN'):
        if token := os.environ.get(name):
            return token
    if shutil.which('gh'):
        result = subprocess.run(['gh', 'auth', 'token', '--hostname', 'github.com'], capture_output=True, text=True)
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    if shutil.which('git'):
        result = subprocess.run(
            ['git', '-c', 'credential.interactive=false', 'credential', 'fill'],
            input='protocol=https\nhost=github.com\n\n', text=True, capture_output=True,
            env={**os.environ, 'GIT_TERMINAL_PROMPT': '0'}, cwd=ROOT,
        )
        if result.returncode == 0:
            values = dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)
            if values.get('password'):
                return values['password']
    if sys.stdin.isatty():
        return getpass.getpass('GitHub token with Contents read access to mssfj/tdt: ')
    raise RuntimeError('Authenticate with gh auth login, an existing Git credential, or GH_TOKEN first')


def open_api(url, token, binary=False):
    headers = {'Authorization': 'Bearer ' + token, 'Accept': 'application/octet-stream' if binary else 'application/vnd.github+json',
               'X-GitHub-Api-Version': '2022-11-28', 'User-Agent': 'tdt-archive-downloader'}
    for attempt in range(5):
        try:
            return OPENER.open(urllib.request.Request(url, headers=headers), timeout=120)
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 4:
                raise RuntimeError(f'GitHub HTTP {error.code}; check repository access and retry') from None
            time.sleep(min(30, 2 ** (attempt + 1)))


def api_json(url, token):
    with open_api(url, token) as response:
        return json.load(response)


def valid_part(path, part):
    return path.is_file() and path.stat().st_size == part['bytes'] and digest_file(path) == part['sha256']


def unpack_bundle(path, bundle, parts, destination):
    expected = set(bundle['parts'])
    with tarfile.open(path, 'r:') as tar:
        members = tar.getmembers()
        if len(members) != len(expected) or {m.name for m in members} != expected:
            raise RuntimeError('Unexpected or duplicate TAR members: ' + bundle['name'])
        for member in members:
            part = parts[member.name]
            if not member.isfile() or member.size != part['bytes'] or Path(member.name).name != member.name:
                raise RuntimeError('Unsafe or invalid TAR member: ' + member.name)
        for member in members:
            part = parts[member.name]
            target = destination / member.name
            if target.exists():
                if valid_part(target, part):
                    continue
                raise RuntimeError('Existing chunk differs; preserve or move it first: ' + str(target))
            temporary = target.with_name(target.name + '.downloading')
            with tar.extractfile(member) as source, temporary.open('wb') as output:
                shutil.copyfileobj(source, output, 1024 * 1024)
            if not valid_part(temporary, part):
                raise RuntimeError('Downloaded chunk integrity mismatch: ' + member.name)
            temporary.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only', nargs='+', metavar='E159', help='Download only these experiments; default: all 23 ZIPs')
    parser.add_argument('--archive-dir', type=Path, default=ROOT.parent.parent / 'archive/doc/experiment_archive_parts')
    parser.add_argument('--list', action='store_true', help='List experiments and storage sizes without authentication')
    args = parser.parse_args()
    manifest_path = ROOT / 'manifest.json'
    archives = select_archives(json.loads(manifest_path.read_text()), args.only)
    if args.list:
        for archive in archives:
            print(f"{archive['file']}: {archive['bytes'] / 1024**3:.2f} GiB ZIP / {len(archive['parts'])} chunks")
        return
    index = json.loads((ROOT / 'release-assets.json').read_text())
    if index['schema_version'] != 1 or index['repository'] != 'mssfj/tdt' or index['manifest_sha256'] != digest_file(manifest_path):
        raise RuntimeError('Release index and manifest do not match')
    entries = {entry['file']: entry for entry in index['archives']}
    pending = []
    args.archive_dir.mkdir(parents=True, exist_ok=True)
    for archive in archives:
        parts = {part['file']: part for part in archive['parts']}
        bundles = entries[archive['file']]['bundles']
        listed = [name for bundle in bundles for name in bundle['parts']]
        if len(listed) != len(parts) or set(listed) != set(parts):
            raise RuntimeError('Incomplete or duplicate bundle index: ' + archive['file'])
        for part in parts.values():
            path = args.archive_dir / part['file']
            if Path(part['file']).name != part['file']:
                raise RuntimeError('Invalid chunk name')
            if path.exists() and not valid_part(path, part):
                raise RuntimeError('Existing chunk differs; preserve or move it first: ' + str(path))
        for bundle in bundles:
            if Path(bundle['name']).name != bundle['name']:
                raise RuntimeError('Invalid bundle name')
            if all((args.archive_dir / name).is_file() for name in bundle['parts']):
                print('Already verified:', bundle['name'])
            else:
                pending.append((bundle, parts))
    if not pending:
        print('All selected chunks are verified. Run restore.py with the same --only / --archive-dir options.')
        return
    token = github_token()
    release = api_json(API + '/releases/tags/' + urllib.parse.quote(index['tag'], safe=''), token)
    assets, page = {}, 1
    while True:
        batch = api_json(f"{API}/releases/{release['id']}/assets?per_page=100&page={page}", token)
        assets.update((asset['name'], asset) for asset in batch)
        if len(batch) < 100:
            break
        page += 1
    for bundle, _ in pending:
        asset = assets.get(bundle['name'])
        if not asset or asset['state'] != 'uploaded' or asset['size'] != bundle['bytes'] or asset.get('digest') != 'sha256:' + bundle['sha256']:
            raise RuntimeError('Release asset metadata differs: ' + bundle['name'])
    for number, (bundle, parts) in enumerate(pending, 1):
        temporary = args.archive_dir / (bundle['name'] + '.downloading')
        print(f"[{number}/{len(pending)}] Downloading {bundle['name']}", flush=True)
        asset = assets[bundle['name']]
        for attempt in range(5):
            try:
                with open_api(asset['url'] + '?nocache=' + str(time.time_ns()), token, binary=True) as response, temporary.open('wb') as output:
                    shutil.copyfileobj(response, output, 1024 * 1024)
                if temporary.stat().st_size != bundle['bytes'] or digest_file(temporary) != bundle['sha256']:
                    raise RuntimeError('Downloaded bundle size/SHA256 mismatch: ' + bundle['name'])
                break
            except (OSError, urllib.error.URLError) as error:
                if attempt == 4:
                    raise RuntimeError('Download interrupted; rerun the same command') from None
                time.sleep(min(30, 2 ** (attempt + 1)))
        unpack_bundle(temporary, bundle, parts, args.archive_dir)
        temporary.unlink()
        print('Verified and unpacked:', bundle['name'], flush=True)
    print('Selected chunks downloaded and SHA256 verified. Run restore.py with the same --only / --archive-dir options.')


if __name__ == '__main__':
    main()
