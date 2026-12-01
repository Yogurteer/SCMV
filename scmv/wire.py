"""Binary wire format (little-endian payloads, 8-byte big-endian length framing).

    REQ1     0x01 | sid[16] | e:u32 | seed[32] | qhat[n]:u32                 client -> server
    RES1     0x11 | sid[16] | Yctr[H*s]:u32                                    server -> client
    REQ2     0x02 | sid[16] | e:u32 | tokens[g*t*32]                           client -> server
    REQ_ONE  0x03 | sid[16] | e:u32 | seed[32] | qhat[n]:u32 | tokens[g*t*32]  one-round variant
    RES_IDS  0x12 | sid[16] | count:u32 | ids[count]:u32                       sent first ...
    RES_Y    0x13 | sid[16] | Ydata[count*s]:u32                               ... then the EMVP rows
    STOP     0x00                                                              both directions
"""
from __future__ import annotations

import socket
import struct
from dataclasses import dataclass

import numpy as np

STOP, REQ1, REQ2, REQ_ONE, RES1, RES_IDS, RES_Y = 0x00, 0x01, 0x02, 0x03, 0x11, 0x12, 0x13
MAX_MESSAGE = 256 * 1024 * 1024
FRAMING_BYTES = 8


@dataclass
class Message:
    kind: int
    sid: bytes = b""
    e: int = 0
    seed: bytes = b""
    qhat: np.ndarray | None = None
    tokens: np.ndarray | None = None
    ids: np.ndarray | None = None
    y: np.ndarray | None = None


def _u32(a) -> bytes:
    return np.ascontiguousarray(a, dtype="<u4").tobytes()


def req1(sid: bytes, e: int, seed: bytes, qhat) -> bytes:
    return bytes([REQ1]) + sid + struct.pack("<I", e) + seed + _u32(qhat)


def req2(sid: bytes, e: int, tokens) -> bytes:
    return bytes([REQ2]) + sid + struct.pack("<I", e) + np.ascontiguousarray(tokens, dtype=np.uint8).tobytes()


def req_one(sid: bytes, e: int, seed: bytes, qhat, tokens) -> bytes:
    return (bytes([REQ_ONE]) + sid + struct.pack("<I", e) + seed + _u32(qhat)
            + np.ascontiguousarray(tokens, dtype=np.uint8).tobytes())


def res1(sid: bytes, y) -> bytes:
    return bytes([RES1]) + sid + _u32(y)


def res_ids(sid: bytes, ids) -> bytes:
    return bytes([RES_IDS]) + sid + struct.pack("<I", len(ids)) + _u32(ids)


def res_y(sid: bytes, y) -> bytes:
    return bytes([RES_Y]) + sid + _u32(y)


def parse(raw: bytes, *, n: int, s: int, g: int, t: int) -> Message:
    kind = raw[0]
    if kind == STOP:
        return Message(STOP)
    sid = raw[1:17]
    if kind in (REQ1, REQ2, REQ_ONE):
        e = struct.unpack("<I", raw[17:21])[0]
        pos = 21
        m = Message(kind, sid, e)
        if kind in (REQ1, REQ_ONE):
            m.seed = raw[pos:pos + 32]
            pos += 32
            m.qhat = np.frombuffer(raw[pos:pos + 4 * n], dtype="<u4").astype(np.uint32)
            pos += 4 * n
        if kind in (REQ2, REQ_ONE):
            m.tokens = np.frombuffer(raw[pos:pos + g * t * 32], dtype=np.uint8).reshape(g, t, 32).copy()
            pos += g * t * 32
        if pos != len(raw):
            raise ValueError("malformed request length")
        return m
    if kind == RES1:
        return Message(kind, sid, y=np.frombuffer(raw[17:], dtype="<u4").reshape(-1, s).astype(np.uint32))
    if kind == RES_IDS:
        count = struct.unpack("<I", raw[17:21])[0]
        ids = np.frombuffer(raw[21:], dtype="<u4").astype(np.uint32)
        if len(ids) != count:
            raise ValueError("malformed id list")
        return Message(kind, sid, ids=ids)
    if kind == RES_Y:
        return Message(kind, sid, y=np.frombuffer(raw[17:], dtype="<u4").reshape(-1, s).astype(np.uint32))
    raise ValueError(f"unknown message kind {kind}")


# ------------------------------------------------------------------- framing


def _read_exact(sock: socket.socket, n: int) -> bytes:
    parts = []
    while n:
        chunk = sock.recv(min(n, 1 << 20))
        if not chunk:
            raise EOFError("connection closed mid-message")
        parts.append(chunk)
        n -= len(chunk)
    return b"".join(parts)


def send(sock: socket.socket, data: bytes) -> None:
    sock.sendall(struct.pack("!Q", len(data)) + data)


def receive(sock: socket.socket) -> bytes:
    n = struct.unpack("!Q", _read_exact(sock, 8))[0]
    if n > MAX_MESSAGE:
        raise ValueError("oversized message")
    return _read_exact(sock, n)
