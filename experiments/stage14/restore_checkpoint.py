"""Restore the one original checkpoint split for transport. No dependencies."""
from pathlib import Path
import hashlib

root = Path(__file__).resolve().parent
target = root / "dense_168_1401.pt"
parts = [root / "checkpoint_parts" / (target.name + f".part{i:02d}") for i in range(5)]
data = b"".join(p.read_bytes() for p in parts)
assert len(data) == 4294381
assert hashlib.sha256(data).hexdigest() == "b9275e58dafdd6a232302368bccc3c56f61e010ebcc5b5867bc9c0c72124b079"
if target.exists() and target.read_bytes() != data:
    raise RuntimeError("Refusing to overwrite a different checkpoint")
target.write_bytes(data)
print("Restored and verified", target)
