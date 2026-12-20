import hashlib
import json
import os
from pathlib import Path
import sys

for directory, entries in json.load(sys.stdin).items():
    root = Path(directory)
    num = size = 0
    for relative, (expected_size, expected_hash) in entries.items():
        path = root / relative
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root):
            continue
        before = path.stat()
        if before.st_uid != os.getuid() or before.st_size != expected_size or before.st_nlink != 1:
            continue
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        after = path.stat()
        if digest != expected_hash or (before.st_ino, before.st_mtime_ns, before.st_size) != (
            after.st_ino,
            after.st_mtime_ns,
            after.st_size,
        ):
            continue
        path.unlink()
        num += 1
        size += before.st_blocks * 512
    print(directory, num, size)
