"""G5 cache folders moved to Drive on 2026-12-07 (stage-close data review). See COLD_STORAGE.md."""
from pathlib import Path


def need(path, label):
    """Return path, or fail naming the Drive archive that holds it (never re-downloads by itself)."""
    path = Path(path)
    if path.exists():
        return path
    raise FileNotFoundError(
        f'{path} is not here: it was moved on 2026-12-07 to Drive マイドライブ/chatcarlo_archive/archive/{label}.tar.zst. '
        f'Restore: zstd -dc {label}.tar.zst | tar -xf - -C "$(cat {label}.origin)", then shasum -a 256 -c {label}.sha256 '
        'from that parent folder (docs/validation/gpu/g5/COLD_STORAGE.md).')
