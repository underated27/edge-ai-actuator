"""Check the distributable tree without loading untrusted model pickles."""
import ast
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
SKIP = {'.git', '.venv', '.pio', '.pio-system', '__pycache__', '.pytest_cache',
        '.tools', 'build', 'feature_cache', 'tmp', '.vscode'}
TOKEN_PATTERNS = [
    re.compile(r'gh[pousr]_[A-Za-z0-9]{30,}'),
    re.compile(r'github_pat_[A-Za-z0-9_]{40,}'),
    re.compile(r'AKIA[A-Z0-9]{16}'),
    re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----'),
]

def files():
    if (ROOT / '.git').exists():
        tracked = subprocess.run(['git', 'ls-files', '-z'], cwd=ROOT, check=True,
                                 capture_output=True).stdout.decode().split('\0')
        if any(tracked):
            return [ROOT/name for name in tracked if name]
    return [p for p in ROOT.rglob('*') if p.is_file()
            and not set(p.relative_to(ROOT).parts) & SKIP]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    errors = []
    checked = files()
    for path in checked:
        rel = path.relative_to(ROOT)
        if set(rel.parts) & SKIP:
            errors.append(f'Rebuildable/private directory tracked: {rel}')
        if path.name == '.DS_Store' or path.name.startswith('~$'):
            errors.append(f'Operating-system/editor file tracked: {rel}')
        if path.name.startswith('.env') and path.name != '.env.example':
            errors.append(f'Local environment file tracked: {rel}')
        if path.stat().st_size >= 100_000_000:
            errors.append(f'File exceeds ordinary GitHub object limit: {rel}')
        if path.suffix == '.py':
            try:
                ast.parse(path.read_text(encoding='utf-8'), filename=str(rel))
            except (SyntaxError, UnicodeError) as error:
                errors.append(f'Python syntax/encoding: {rel}: {error}')
        if path.suffix.lower() in {'.py','.md','.json','.yml','.yaml','.ini','.toml','.h','.ino','.sh','.txt','.cff'}:
            text = path.read_text(encoding='utf-8')
            if any(pattern.search(text) for pattern in TOKEN_PATTERNS):
                errors.append(f'Potential credential: {rel} (value omitted)')
        if path.suffix.lower() == '.md':
            for raw in re.findall(r'!?\[[^\]]*\]\(([^\n)]+)\)', path.read_text(encoding='utf-8')):
                target = raw.split(' "',1)[0].strip('<> ')
                parts = urlsplit(target)
                if parts.scheme or parts.netloc or not parts.path:
                    continue
                if not (path.parent / unquote(parts.path)).exists():
                    errors.append(f'Missing local link: {rel} -> {target}')

    for name in ('default', 'commissioned'):
        folder = ROOT / 'ml/artifacts' / name
        manifest = json.loads((folder/'training_manifest.json').read_text())
        if sha(folder/'model.joblib') != manifest['files']['model.joblib']['sha256']:
            errors.append(f'Model checksum mismatch: {name}')
    for name in ('default','smoke'):
        folder = ROOT/'data/processed'/name
        manifest = json.loads((folder/'manifest.json').read_text())
        for filename, info in manifest['files'].items():
            if sha(folder/filename) != info['sha256']:
                errors.append(f'Processed dataset checksum mismatch: {name}/{filename}')
    export = json.loads((ROOT/'embedded/export_manifest.json').read_text())
    if sha(ROOT/'embedded/model.h') != export['header_sha256']:
        errors.append('Exported forest header checksum mismatch')
    if sha(ROOT/'ml/artifacts/commissioned/model.joblib') != export['model_sha256']:
        errors.append('Exported forest is not the saved commissioned model')
    if errors:
        print('\n'.join(errors), file=sys.stderr)
        return 1
    print(f'PASS: {len(checked)} files; syntax, local links, credential patterns, sizes and artifact checksums.')
    print('Pattern checks do not replace human review or a full secret-scanner service.')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
