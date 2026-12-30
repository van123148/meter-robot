"""Install the inference files for Meter Robot. All downloads are checksum pinned."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile
import requests

ROOT = Path(__file__).resolve().parent
WEIGHTS_URL = 'https://github.com/van123148/meter-robot/releases/download/models/meter-weights.zip'
OCR = 'https://github.com/JaidedAI/EasyOCR/releases/download/'
GAUGE = 'https://media.githubusercontent.com/media/ethz-asl/analog_gauge_reader/main/models/'
EXTERNAL = {
    'models/ocr/craft_mlt_25k.pth': OCR + 'pre-v1.1.6/craft_mlt_25k.zip',
    'models/ocr/english_g2.pth': OCR + 'v1.3/english_g2.zip',
    'models/eth_segmentation_model.pt': GAUGE + 'segmentation_model.pt',
    'models/eth_gauge_detection_model.pt': GAUGE + 'gauge_detection_model.pt',
}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def fetch(url, target):
    with requests.get(url, stream=True, timeout=(20, 180)) as r:
        r.raise_for_status()
        with target.open('wb') as f:
            for block in r.iter_content(1024 * 1024):
                f.write(block)


def install(archive=None, check_only=False, *, root=ROOT):
    spec = json.loads((root / 'config/model_files.json').read_bytes())
    expected = {**spec['files'], **spec['external']}
    if EXTERNAL.keys() != spec['external'].keys():
        raise ValueError('Inconsistent external model list')
    missing = []
    for name, h in expected.items():
        dest = (root / name).resolve()
        if not dest.is_relative_to((root / 'models').resolve()):
            raise ValueError('Not a model path')
        if not dest.is_file():
            missing.append(name)
        elif digest(dest) != h:
            raise ValueError(f'Existing file differs from public model set: {name}. Use a clean directory.')
    if not missing:
        print(f'All {len(expected)} files verified.')
        return
    if check_only:
        raise SystemExit(f'{len(missing)} model files missing. Run python setup_models.py first.')
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        work = Path(tmp)
        if any(name in spec['files'] for name in missing):
            if archive is None:
                archive = work / 'meter-weights.zip'
                print('Downloading project weights ...', flush=True)
                fetch(WEIGHTS_URL, archive)
            if digest(archive) != spec['package_sha256']:
                raise ValueError('Model archive checksum mismatch')
            with zipfile.ZipFile(archive) as z:
                for name in missing:
                    if name not in spec['files']:
                        continue
                    out = work / name
                    out.parent.mkdir(exist_ok=True, parents=True)
                    out.write_bytes(z.read(name))
        for name in missing:
            if name not in EXTERNAL:
                continue
            print('Fetching upstream dependency', name, flush=True)
            url = EXTERNAL[name]
            out = work / name
            out.parent.mkdir(exist_ok=True, parents=True)
            if url.endswith('.zip'):
                upstream = work / url.split('/')[-1]
                fetch(url, upstream)
                with zipfile.ZipFile(upstream) as z:
                    out.write_bytes(z.read(out.name))
            else:
                fetch(url, out)
        for name in missing:
            if digest(work / name) != expected[name]:
                raise ValueError(f'Checksum mismatch for {name}')
        for name in missing:
            target = root / name
            target.parent.mkdir(exist_ok=True, parents=True)
            os.replace(work / name, target)
    print(f'Installed {len(missing)} files. All {len(expected)} files verified.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, help='Use a local meter-weights.zip')
    p.add_argument('--check', action='store_true', help='Check installed files offline')
    args = p.parse_args()
    install(args.archive, args.check)
