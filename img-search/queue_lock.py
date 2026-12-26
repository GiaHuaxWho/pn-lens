"""Khóa dùng chung khi ghi queue.jsonl: cùng quy ước `<file>.lock` với tools/telegram-publisher/safe-json.mjs
và vpc-knowledge-hub/src/lib/json-state.ts. Sửa quy ước ở một bên thì phải sửa cả ba.

    with file_lock(QUEUE): đọc, sửa, ghi (nhanh, không gọi mạng trong này)
"""
import os, random, time
from contextlib import contextmanager
from pathlib import Path

WAIT_S, STALE_S = 10, 30


@contextmanager
def file_lock(file, wait=WAIT_S):
    lock, token = Path(f"{file}.lock"), f"py-{os.getpid()}-{os.urandom(4).hex()}"
    deadline = time.monotonic() + wait
    while True:
        try:
            with open(lock, "x", encoding="utf-8") as fh:
                fh.write(token)
            break
        except (FileExistsError, PermissionError):  # PermissionError: Windows đang xóa dở file khóa cũ
            pass
        try:
            if time.time() - lock.stat().st_mtime > STALE_S:
                lock.unlink(missing_ok=True)
                continue
        except OSError:
            pass  # khóa vừa được nhả
        if time.monotonic() > deadline:
            raise TimeoutError(f"{Path(file).name} đang bị tiến trình khác giữ quá lâu. Thử lại sau vài giây.")
        time.sleep(random.uniform(0.02, 0.05))
    try:
        yield
    finally:
        try:
            if lock.read_text(encoding="utf-8") == token:
                lock.unlink(missing_ok=True)
        except OSError:
            pass
