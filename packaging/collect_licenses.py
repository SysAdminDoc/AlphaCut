#!/usr/bin/env python3
"""Collect original license files for the installed runtime, without rewriting them."""
import hashlib
from importlib import metadata
import json
from pathlib import Path
import shutil
import sys

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs/distribution'


def main():
    names = ['PyQt6', 'Pillow', 'numpy', 'scipy', 'onnxruntime', 'pyinstaller']
    seen = {}
    while names:
        dist = metadata.distribution(names.pop())
        name = dist.metadata['Name']
        if name.casefold() in seen:
            continue
        seen[name.casefold()] = dist
        for raw in dist.requires or []:
            requirement = Requirement(raw)
            if requirement.marker is None or requirement.marker.evaluate({'extra': ''}):
                names.append(requirement.name)
    packages = []
    for dist in sorted(seen.values(), key=lambda item: item.metadata['Name'].casefold()):
        record = {'name': dist.metadata['Name'], 'version': dist.version, 'files': []}
        for file in dist.files or []:
            base = Path(str(file)).name.casefold()
            if not any(term in base for term in ('license', 'copying', 'notice', 'copyright')):
                continue
            original = Path(dist.locate_file(file)).resolve()
            if not original.is_file() or original.suffix in {'.py', '.pyc', '.pyd'}:
                continue
            relative = Path('licenses') / record['name'] / str(file).replace('\\', '/').replace('../', '')
            target = OUT / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, target)
            record['files'].append({'path': relative.as_posix(),
                                    'sha256': hashlib.sha256(target.read_bytes()).hexdigest()})
        packages.append(record)
    python_license = OUT / 'licenses/Python/LICENSE.txt'
    python_license.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(sys.base_prefix) / 'LICENSE.txt', python_license)
    (OUT / 'runtime-components.json').write_text(json.dumps(packages, indent=2) + '\n', encoding='utf-8', newline='\n')
    print(json.dumps({'components': len(packages), 'licenseFiles': sum(len(item['files']) for item in packages) + 1}))


if __name__ == '__main__':
    main()
