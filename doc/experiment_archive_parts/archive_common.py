"""Shared selection and integrity helpers for experiment archives."""
import hashlib
import re


def digest_file(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def select_archives(archives, experiments):
    if not experiments:
        return archives
    wanted = {value.upper() for value in experiments}
    if any(not re.fullmatch(r'E\d+', value) for value in wanted):
        raise ValueError('--only expects experiment IDs such as E159')
    selected, matched = [], set()
    for archive in archives:
        ids = set(re.findall(r'E\d+', archive['file']))
        for first, last in re.findall(r'E(\d+)-E(\d+)', archive['file']):
            ids.update(f'E{number}' for number in range(int(first), int(last) + 1))
        if hits := wanted & ids:
            selected.append(archive)
            matched.update(hits)
    if missing := wanted - matched:
        raise ValueError('No archived experiment: ' + ', '.join(sorted(missing)))
    return selected
