"""Lossless transport for disposable unified PPO shards on Linux.

Run `repack.py pack ROOT --workers 24` in the generation scratch directory,
before archiving ROOT/games. Run `repack.py unpack ROOT --workers 8` on a
freshly extracted shard before normal merge. Both operations check hashes
from ROOT/starts.jsonl. Leave all non-PPO files and native receipts alone.

Wire members keep their numeric .ppo filenames. The optional transport
header is followed by one zstd frame containing the original BSPPO002 bytes.
The receiver regenerates the exact native gzip with zlib, including its header
and footer. Unmodified gzip members are supported, including older archives.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import ctypes as ct
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import stat
import struct
import tempfile
import time
import zlib

HEADER = struct.Struct('<8sII32s')
MAGIC = b'PPOZST01'
GZIP = b'\x1f\x8b'
MAX_FILE = 128 << 20
MAX_RAW = 256 << 20
LEVEL = 8


def check(ok, why):
    if not ok:
        raise ValueError(why)


@lru_cache(maxsize=1)
def library():
    lib = ct.CDLL('libzstd.so.1')
    ptr, size = ct.c_void_p, ct.c_size_t
    for name, output, args in (
        ('ZSTD_compress', size, (ptr,size,ptr,size,ct.c_int)),
        ('ZSTD_decompress', size, (ptr,size,ptr,size)),
        ('ZSTD_getFrameContentSize', ct.c_ulonglong, (ptr,size)),
        ('ZSTD_findFrameCompressedSize', size, (ptr,size)),
        ('ZSTD_isError', ct.c_uint, (size,)),
        ('ZSTD_getErrorCode', ct.c_int, (size,)),
    ):
        fn = getattr(lib,name)
        fn.argtypes = args
        fn.restype = output
    return lib


def unpack(blob):
    """Restore a transported tape. Never allocate based on an unchecked length."""
    check(18 <= len(blob) <= MAX_FILE, 'invalid PPO member size')
    if blob.startswith(GZIP):
        return blob
    check(len(blob) > HEADER.size, 'short PPO transport header')
    magic, size, raw_size, digest = HEADER.unpack_from(blob)
    check(magic == MAGIC and len(blob) < size <= MAX_FILE and 16 <= raw_size <= MAX_RAW,
          'invalid PPO transport header')
    lib = library()
    frame = blob[HEADER.size:]
    check(lib.ZSTD_getFrameContentSize(frame,len(frame)) == raw_size and
          lib.ZSTD_findFrameCompressedSize(frame,len(frame)) == len(frame),
          'invalid zstd size or trailing frame')
    raw = ct.create_string_buffer(raw_size)
    check(lib.ZSTD_decompress(raw,raw_size,frame,len(frame)) == raw_size
          and raw[:8] == b'BSPPO002', 'invalid compressed PPO tape')
    # Match Linux gzopen("wb1") used in trace_rl.rs.
    encoder = zlib.compressobj(1,wbits=31)
    out = encoder.compress(raw) + encoder.flush()
    check(len(out) == size and hashlib.sha256(out).digest() == digest,
          'failed to reproduce original PPO gzip bytes')
    return out


def pack(blob):
    """Verify the entire decoder on the sender, including byte-for-byte gzip equality."""
    check(18 <= len(blob) <= MAX_FILE and blob.startswith(GZIP), 'invalid native PPO gzip')
    size = int.from_bytes(blob[-4:],'little')
    if size > MAX_RAW or len(blob) <= HEADER.size+1:
        return blob
    decoder = zlib.decompressobj(31)
    raw = decoder.decompress(blob,size+1)
    check(decoder.eof and not decoder.unused_data and len(raw) == size and
          raw.startswith(b'BSPPO002'), 'invalid native PPO tape')
    # Allocate at most the original transfer size. If the zstd frame cannot
    # produce a saving, the existing gzip remains byte-identical.
    lib = library()
    frame = ct.create_string_buffer(len(blob)-HEADER.size-1)
    n = lib.ZSTD_compress(frame,len(frame),raw,size,LEVEL)
    del raw
    if lib.ZSTD_isError(n):
        if lib.ZSTD_getErrorCode(n) == 70:  # ZSTD_error_dstSize_tooSmall
            return blob
        raise ValueError('zstd compression failed')
    wire = HEADER.pack(MAGIC,len(blob),size,hashlib.sha256(blob).digest()) + frame[:n]
    check(unpack(wire) == blob, 'PPO gzip reproduction mismatch at source')
    return wire


def process(task):
    mode,path,size,digest = task
    blob = path.read_bytes()
    restored = unpack(blob) if mode == 'unpack' else blob
    check(len(restored) == size and hashlib.sha256(restored).hexdigest() == digest,
          f'{path.name} differs from native tape receipt')
    result = pack(blob) if mode == 'pack' else restored
    if result is not blob:
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
            try:
                tmp.write(result)
                tmp.close()
                os.replace(tmp.name,path)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
    return len(blob),len(result),int(result is not blob)


def tasks(mode,root):
    games = root/'games'
    receipts = root/'starts.jsonl'
    check(stat.S_ISDIR(games.lstat().st_mode) and stat.S_ISREG(receipts.lstat().st_mode)
          and 0 < receipts.stat().st_size <= MAX_FILE, 'invalid native shard')
    work, seen = [], set()
    total = 0
    with receipts.open('rb') as f:
        for slot,line in enumerate(iter(lambda:f.readline(2**20+1), b'')):
            check(slot < 1500 and len(line) <= 2**20, 'excessive start record')
            row = json.loads(line)
            # Replacement pairs use split-specific reserve indices with gaps.
            index = row['index']
            check(type(index) is int and 0 <= index < 1500 and index not in seen, 'invalid start')
            seen.add(index)
            if 'error' in row:
                continue
            name = games/f'{index}.ppo'
            meta = name.lstat()
            size = row['sizes']['ppo']
            check(stat.S_ISREG(meta.st_mode) and type(size) is int and
                  18 <= meta.st_size <= size <= MAX_FILE, 'invalid PPO file')
            total += size
            check(total < 8 << 30, 'excessive shard size')
            work.append((mode,name,size,row['sha256']['ppo']))
    check(work and {p.name for p in games.glob('*.ppo')} == {p.name for _,p,_,_ in work},
          'unexpected PPO tape set')
    return sorted(work,key=lambda t:t[2],reverse=True)


def convert(mode,root,workers):
    start = time.monotonic()
    check(mode in ('pack','unpack') and 1 <= workers <= (24 if mode == 'pack' else 8),
          'invalid conversion mode or worker count')
    work = tasks(mode,Path(root))
    with ProcessPoolExecutor(max_workers=min(workers,len(work))) as pool:
        rows = list(pool.map(process,work))
    before,after,changed = map(sum,zip(*rows))
    return dict(mode=mode,level=LEVEL,workers=workers,tapes=len(rows),changed=changed,
                source_bytes=before,result_bytes=after,seconds=time.monotonic()-start)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('pack','unpack'))
    parser.add_argument('root',type=Path)
    parser.add_argument('--workers',type=int,default=8)
    print(json.dumps(convert(**vars(parser.parse_args()))))
