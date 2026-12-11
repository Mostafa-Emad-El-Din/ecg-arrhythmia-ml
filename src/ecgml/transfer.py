"""Sign exported checkpoints and authenticate them before restoring a bundle."""

import hashlib
import hmac
import io
import os
import secrets
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

from .config import ARTIFACTS
from .constants import DEEP_IDS, MODEL_IDS
from .utils import read_json, write_json

MAX_BUNDLE = 55_000_000
COMMON = {"meta.json", "preprocessor.joblib"}


def signing_key() -> bytes:
    if secret := os.environ.get("CARDIOTRACE_BUNDLE_KEY"):
        return secret.encode()
    path = ARTIFACTS / "user_models" / ".signing-key"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as handle:
            handle.write(secrets.token_bytes(32))
    except FileExistsError:
        pass
    return path.read_bytes()


def signature(files: dict[str, bytes]) -> bytes:
    manifest = b"".join(name.encode() + b"\0" + hashlib.sha256(data).digest() for name, data in sorted(files.items()))
    return hmac.digest(signing_key(), manifest, "sha256").hex().encode()


def bundle_files(name: str) -> set[str]:
    return COMMON | ({"model.pt", "arch.json"} if name in DEEP_IDS else {"model.joblib"})


def pack_bundle(directory: Path, output: io.BytesIO) -> None:
    meta = read_json(directory / "meta.json")
    files = {name: (directory / name).read_bytes() for name in bundle_files(meta["name"])}
    with ZipFile(output, "w", ZIP_DEFLATED) as zipped:
        for name, content in files.items():
            zipped.writestr(name, content)
        zipped.writestr("signature.txt", signature(files))


def restore_bundle(content: bytes, user_root: Path) -> str:
    if len(content) > MAX_BUNDLE:
        raise ValueError("Use a model zip of at most 55 MB.")
    try:
        with ZipFile(io.BytesIO(content)) as zipped:
            entries = zipped.infolist()
            names = {i.filename for i in entries}
            accepted = [bundle_files(model) | {"signature.txt"} for model in ("mlp", "random_forest")]
            if len(entries) != len(names) or names not in accepted or sum(i.file_size for i in entries) > MAX_BUNDLE:
                raise ValueError("The zip does not contain a recognized, bounded CardioTrace bundle.")
            files = {name: zipped.read(name) for name in names}
    except (BadZipFile, RuntimeError, NotImplementedError) as error:
        raise ValueError("Choose an intact CardioTrace model zip.") from error
    if not hmac.compare_digest(files.pop("signature.txt"), signature(files)):
        raise ValueError("This bundle was not signed by this installation.")
    user_root.mkdir(parents=True, exist_ok=True)
    model_id = f"user-{uuid4().hex}"
    with TemporaryDirectory(dir=user_root) as temporary:
        target = Path(temporary) / model_id
        target.mkdir()
        for name, data in files.items():
            (target / name).write_bytes(data)
        meta = read_json(target / "meta.json")
        if (meta.get("name") not in MODEL_IDS or meta.get("source") != "user"
                or set(files) != bundle_files(meta["name"])):
            raise ValueError("Model metadata is invalid.")
        write_json(target / "meta.json", {**meta, "model_id": model_id})
        target.rename(user_root / model_id)
    return model_id
