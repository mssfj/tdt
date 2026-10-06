"""Restore verified experiment ZIPs from locally archived chunks."""
import argparse
import hashlib
import json
from pathlib import Path

from archive_common import digest_file, select_archives


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--archive-dir', type=Path,
        default=root.parent.parent / 'archive/doc/experiment_archive_parts',
        help='Directory containing the .zip.partNNN files (default: archive/doc/experiment_archive_parts)',
    )
    parser.add_argument('--only', nargs='+', metavar='E159', help='Restore only these experiments; default: all ZIPs')
    args = parser.parse_args()
    archives = select_archives(json.loads((root / 'manifest.json').read_text()), args.only)
    # Check all inputs before writing any ZIP. Fresh clones download preserved chunks from the Release.
    pending = []
    for archive in archives:
        target = root.parent / archive['file']
        if target.exists():
            if digest_file(target) != archive['sha256']:
                raise RuntimeError(f'Existing archive differs; preserve or move it first: {target}')
            print('Already verified:', target.name)
            continue
        for part in archive['parts']:
            source = args.archive_dir / part['file']
            if not source.is_file():
                raise FileNotFoundError(
                    f'Missing archived chunk: {source}. Copy the preserved chunks into '
                    'archive/doc/experiment_archive_parts/ or pass --archive-dir PATH.'
                )
        pending.append((archive, target))
    for archive, target in pending:
        temporary = target.with_suffix(target.suffix + '.restoring')
        if temporary.exists():
            raise FileExistsError(f'Preserve or remove the previous partial restore first: {temporary}')
        total = hashlib.sha256()
        with temporary.open('xb') as output:
            for part in archive['parts']:
                source = args.archive_dir / part['file']
                part_hash = hashlib.sha256()
                part_bytes = 0
                with source.open('rb') as stream:
                    while data := stream.read(1024 * 1024):
                        part_bytes += len(data)
                        part_hash.update(data)
                        total.update(data)
                        output.write(data)
                if part_bytes != part['bytes'] or part_hash.hexdigest() != part['sha256']:
                    raise RuntimeError(f'Archived chunk size or SHA256 mismatch: {source}')
        if temporary.stat().st_size != archive['bytes'] or total.hexdigest() != archive['sha256']:
            raise RuntimeError(f'Restored ZIP size or SHA256 mismatch: {temporary}')
        temporary.replace(target)
        print('Restored and verified:', target.name)


if __name__ == '__main__':
    main()
