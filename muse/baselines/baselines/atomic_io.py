"""Crash-safe writes for everything a later reader trusts.

The rule: a destination path is either absent, or complete. Never half-written.

  * A file is written to a sibling temp path, fsynced, then `os.replace`d over
    the destination. A kill or ENOSPC mid-write raises inside the temp write,
    the temp file is unlinked, and the destination is untouched.
  * A directory is written into a sibling staging directory and published in
    one of two ways. If the destination does not exist yet, the staging dir is
    renamed onto it, which is one atomic step. If it does exist (the run dir
    already holds checkpoints, say), files are moved in one by one with
    `os.replace`, with the files that readers use as a completeness signal
    published last, in the order given.

Every temp and staging name starts with a dot and carries the pid, so the
layer iterators in lora_init (which match `*.pt`) and Trainer's checkpoint
glob (`checkpoint-*`) never see one in flight, and debris from a crash is
easy to recognise and remove.
"""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import uuid
from typing import Iterator, Sequence


def fsync_dir(path: str) -> None:
    """Persist a directory entry, so a rename survives a crash or power loss."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return  # some filesystems refuse to open dirs; the rename is still atomic
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def fsync_file(path: str) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _temp_name(path: str, kind: str = "tmp") -> str:
    d = os.path.dirname(path) or "."
    return os.path.join(d, f".{os.path.basename(path)}.{kind}-{os.getpid()}-{uuid.uuid4().hex[:8]}")


@contextlib.contextmanager
def atomic_path(path: str) -> Iterator[str]:
    """Yield a temp path in the same directory, then rename it over `path`.

    The temp file is unlinked if the body raises, so a crash leaves no debris
    that could be mistaken for the real file.
    """
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    tmp = _temp_name(path)
    try:
        yield tmp
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    os.replace(tmp, path)
    fsync_dir(d)


def atomic_json_dump(obj, path: str, **kwargs) -> None:
    with atomic_path(path) as tmp:
        with open(tmp, "w") as f:
            json.dump(obj, f, **kwargs)
            f.flush()
            os.fsync(f.fileno())


def atomic_text_dump(text: str, path: str) -> None:
    with atomic_path(path) as tmp:
        with open(tmp, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())


def atomic_torch_save(obj, path: str) -> None:
    import torch

    with atomic_path(path) as tmp:
        with open(tmp, "wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())


def atomic_create_json(obj, path: str, **kwargs) -> bool:
    """Create `path` with `obj` only if it does not exist. True if we created it.

    `O_EXCL` alone leaves a window where the file exists but is still empty; a
    reader that finds it cannot tell a slow writer from a dead one. Writing the
    complete payload to a temp file and hard-linking it onto `path` makes the
    file appear with its full contents or not at all.
    """
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    tmp = _temp_name(path, "lock")
    try:
        with open(tmp, "w") as f:
            json.dump(obj, f, **kwargs)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError:
            return False
        fsync_dir(d)
        return True
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def make_staging_dir(final_dir: str, create: bool = True) -> str:
    """A staging path next to `final_dir`, on the same filesystem."""
    parent = os.path.dirname(os.path.abspath(final_dir))
    os.makedirs(parent, exist_ok=True)
    staging = os.path.join(parent, f".staging-{os.path.basename(final_dir)}-{os.getpid()}-{uuid.uuid4().hex[:8]}")
    if create:
        os.makedirs(staging)
    return staging


def _walk_files(root: str) -> list[str]:
    out = []
    for dirpath, _, names in os.walk(root):
        for n in names:
            out.append(os.path.relpath(os.path.join(dirpath, n), root))
    return sorted(out)


def publish_dir(staging: str, final_dir: str, publish_last: Sequence[str] = ()) -> None:
    """Make the contents of `staging` visible at `final_dir`, then remove `staging`.

    `final_dir` absent: fsync everything and rename the directory in one step.
    `final_dir` present: `os.replace` each file into it, with any file whose
    basename is listed in `publish_last` moved last, in that order. Readers
    that check for one of those files therefore never see the rest missing.
    """
    files = _walk_files(staging)
    for rel in files:
        fsync_file(os.path.join(staging, rel))

    parent = os.path.dirname(os.path.abspath(final_dir))
    if not os.path.exists(final_dir):
        os.rename(staging, final_dir)
        fsync_dir(parent)
        return

    order = {name: i for i, name in enumerate(publish_last)}
    files.sort(key=lambda rel: (order.get(os.path.basename(rel), -1), rel))
    touched = set()
    for rel in files:
        dst = os.path.join(final_dir, rel)
        dst_dir = os.path.dirname(dst)
        os.makedirs(dst_dir, exist_ok=True)
        os.replace(os.path.join(staging, rel), dst)
        touched.add(dst_dir)
    for d in touched:
        fsync_dir(d)
    shutil.rmtree(staging, ignore_errors=True)


@contextlib.contextmanager
def staged_dir(final_dir: str, publish_last: Sequence[str] = ()) -> Iterator[str]:
    """Yield a staging dir to write into; publish it to `final_dir` on success.

    The staging dir is NOT pre-created, so savers that insist on creating their
    output directory themselves (save_pretrained, save_delta_adapter) work
    unchanged. On any exception the staging dir is removed and nothing reaches
    `final_dir`.
    """
    staging = make_staging_dir(final_dir, create=False)
    try:
        yield staging
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    if not os.path.isdir(staging):
        return  # the saver wrote nothing (e.g. a non-main rank); nothing to publish
    publish_dir(staging, final_dir, publish_last)
