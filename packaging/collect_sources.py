#!/usr/bin/env python3
"""Download release dependency sources and preserve their provenance."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from importlib import metadata
import json
from pathlib import Path
import shutil
import sys
import tarfile

import requests

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cache', type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    records = json.loads((ROOT / 'docs/distribution/runtime-components.json').read_text(encoding='utf-8'))
    cache = {}
    if args.cache:
        for record in json.loads((args.cache / 'sources.json').read_text(encoding='utf-8')):
            cache[(record['name'].casefold(), record['version'])] = record

    def download(name, version, url, filename, expected=None, identity='publisher SHA-256'):
        file = out / filename
        if file.parent != out:
            raise ValueError('Unsafe source filename')
        if not file.exists():
            cached = cache.get((name.casefold(), version))
            if cached and cached.get('sha256') == expected and args.cache:
                candidate = args.cache / cached['file']
                if candidate.is_file() and hashlib.sha256(candidate.read_bytes()).hexdigest() == expected:
                    shutil.copyfile(candidate, file)
            if not file.exists():
                with requests.get(url, stream=True, timeout=90) as response:
                    response.raise_for_status()
                    with file.open('xb') as handle:
                        for chunk in response.iter_content(1024 * 1024):
                            handle.write(chunk)
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        if expected and digest != expected:
            raise RuntimeError('Source hash mismatch: ' + filename)
        return {'name': name, 'version': version, 'url': url, 'file': filename,
                'sha256': digest, 'bytes': file.stat().st_size, 'verification': identity}

    def collect(record):
        name, version = record['name'], record['version']
        if name.casefold() == 'pyqt6-qt6':
            return None
        source_repos = {'onnxruntime': 'microsoft/onnxruntime', 'flatbuffers': 'google/flatbuffers'}
        if name.casefold() in source_repos:
            repository = source_repos[name.casefold()]
            url = f'https://api.github.com/repos/{repository}/git/ref/tags/v{version}'
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            obj = response.json()['object']
            if obj['type'] == 'tag':
                response = requests.get(obj['url'], timeout=30)
                response.raise_for_status()
                obj = response.json()['object']
            if obj['type'] != 'commit':
                raise ValueError('Unexpected source tag target')
            commit = obj['sha']
            result = download(name, version, f'https://codeload.github.com/{repository}/tar.gz/{commit}',
                              f'{name}-{version}-{commit[:12]}.tar.gz', identity='GitHub release tag resolved to commit; download SHA-256 recorded')
            result['commit'] = commit
            return result
        response = requests.get(f'https://pypi.org/pypi/{name}/{version}/json', timeout=30)
        response.raise_for_status()
        source = next((item for item in response.json()['urls'] if item['packagetype'] == 'sdist'), None)
        if source is None:
            raise RuntimeError(f'No source archive is listed for {name} {version}')
        return download(name, version, source['url'], source['filename'], source['digests']['sha256'])

    with ThreadPoolExecutor(max_workers=4) as pool:
        result = [item for item in pool.map(collect, records) if item]
    qt_version = metadata.version('PyQt6-Qt6')
    for module in ('qtbase', 'qtsvg', 'qtimageformats', 'qttranslations'):
        name = f'{module}-everywhere-src-{qt_version}.tar.xz'
        series = '.'.join(qt_version.split('.')[:2])
        url = f'https://download.qt.io/archive/qt/{series}/{qt_version}/submodules/{name}'
        response = requests.get(url + '.sha256', timeout=30)
        response.raise_for_status()
        record = download(module, qt_version, url, name, response.text.split()[0])
        result.append(record)
        with tarfile.open(out / name) as archive:
            for item in archive.getmembers():
                path = Path(item.name)
                if not item.isfile() or not any(token in path.name.casefold() for token in ('license', 'copying', 'copyright', 'notice', 'qt_attribution')):
                    continue
                if path.is_absolute() or '..' in path.parts:
                    raise ValueError('Unsafe source archive path')
                target = ROOT / 'docs/distribution/licenses/Qt-upstream' / module / Path(*path.parts[1:])
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(item) as handle:
                    target.write_bytes(handle.read())
    py_version = '.'.join(map(str, sys.version_info[:3]))
    result.append(download('Python', py_version, f'https://www.python.org/ftp/python/{py_version}/Python-{py_version}.tar.xz',
                           f'Python-{py_version}.tar.xz', identity='Official Python release URL; download SHA-256 recorded'))
    (out / 'sources.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    shutil.copyfile(out / 'sources.json', ROOT / 'docs/distribution/source-manifest.json')
    print(json.dumps({'sourceArchives': len(result), 'bytes': sum(item['bytes'] for item in result)}))


if __name__ == '__main__':
    main()
