"""Download and verify the frozen Release weights. Python standard library only."""
import argparse, hashlib, json, shutil, subprocess, tempfile, urllib.request, zipfile
from pathlib import Path

def install(archive, root, manifest):
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != manifest['sha256']:
        raise ValueError('Weights archive SHA-256 mismatch')
    with zipfile.ZipFile(archive) as z:
        if set(z.namelist()) != set(manifest['files']):
            raise ValueError('Unexpected archive members')
        for name, expected in manifest['files'].items():
            target = (root/name).resolve()
            if not target.is_relative_to(root.resolve()):
                raise ValueError('Unsafe archive path')
            data = z.read(name)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError('Weight SHA-256 mismatch: '+name)
            if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() != expected:
                raise FileExistsError('Preserving differing local weight: '+name)
        for name in manifest['files']:
            target = root/name
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(z.read(name))
    print('Verified and installed', len(manifest['files']), 'frozen model files.')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', help='Public GitHub Release weights.zip URL')
    parser.add_argument('--archive', type=Path, help='Already downloaded weights.zip')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    manifest = json.loads((root/'weights_manifest.json').read_text(encoding='utf-8'))
    if args.archive:
        install(args.archive, root, manifest)
        return
    url = args.url
    if not url:
        remote = subprocess.check_output(['git', 'remote', 'get-url', 'origin'], cwd=root, text=True).strip()
        if remote.startswith('git@github.com:'):
            remote = 'https://github.com/'+remote.split(':',1)[1]
        if not remote.startswith('https://github.com/'):
            parser.error('Use --url with the public Release weights.zip URL')
        url = remote.removesuffix('.git').rstrip('/')+'/releases/download/final-20261124/weights.zip'
    if not url.startswith('https://'):
        parser.error('The download URL must use HTTPS')
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp)/'weights.zip'
        print('Downloading', url)
        urllib.request.urlretrieve(url, archive)
        install(archive, root, manifest)

if __name__ == '__main__':
    main()
