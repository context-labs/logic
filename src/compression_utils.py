"""
Utilities for compressing and decompressing logprob payloads.

These functions mirror the TypeScript implementation used in verification-server,
providing a binary format suitable for transport and storage while preserving
precision necessary for verification workflows.
"""

from __future__ import annotations

import base64
import gzip
import math
from collections.abc import Sequence
from typing import Any, TypedDict

INVALID_TOKEN_FALLBACK_ID = -1
_ROUND_PRECISION = 12
_DELTA_SCALE = 1000


class LogprobTopDict(TypedDict, total=False):
    token: str
    token_id: int
    logprob: float
    bytes: Any


class LogprobContentDict(TypedDict, total=False):
    token: str
    token_id: int
    logprob: float
    bytes: Any
    top_logprobs: list[LogprobTopDict]


class LogprobsDict(TypedDict):
    content: list[LogprobContentDict]


class LogprobTopWithIdsDict(TypedDict):
    token_id: int
    logprob: float


class LogprobContentWithIdsDict(TypedDict):
    token_id: int
    logprob: float
    top_logprobs: list[LogprobTopWithIdsDict]


class LogprobsWithIdsDict(TypedDict):
    content: list[LogprobContentWithIdsDict]


def parse_token_id_from_logprobs_token_string(token: str) -> int:
    """
    Extract the token id from a string emitted by vLLM (e.g. ``token_id:123``).

    Returns ``INVALID_TOKEN_FALLBACK_ID`` when the token cannot be parsed.
    """
    if not isinstance(token, str):
        return INVALID_TOKEN_FALLBACK_ID
    parts = token.split("token_id:")
    if len(parts) != 2:
        return INVALID_TOKEN_FALLBACK_ID
    try:
        return int(parts[1])
    except (TypeError, ValueError):
        return INVALID_TOKEN_FALLBACK_ID


def encode_uvarint(value: int) -> bytes:
    """
    Encode an integer as an unsigned varint while preserving the sentinel ``-1``.
    """
    if value == INVALID_TOKEN_FALLBACK_ID:
        return bytes((0x80, 0x00))
    if value < 0:
        raise ValueError(
            f"encode_uvarint received negative value {value}. Varints must be unsigned or -1 sentinel."
        )
    out = bytearray()
    remaining = value
    while True:
        byte = remaining & 0x7F
        remaining >>= 7
        if remaining:
            byte |= 0x80
        out.append(byte)
        if not remaining:
            break
    return bytes(out)


def decode_uvarint(data: bytes | bytearray | memoryview, offset: int) -> tuple[int, int]:
    """
    Decode an unsigned varint from ``data`` starting at ``offset``.

    Returns the decoded integer and the number of bytes consumed.
    """
    if offset >= len(data):
        raise ValueError("Offset beyond end of buffer")

    first_byte = data[offset]
    if first_byte == 0x80:
        if offset + 1 >= len(data):
            raise ValueError("Incomplete varint sequence")
        if data[offset + 1] == 0x00:
            return INVALID_TOKEN_FALLBACK_ID, 2

    value = 0
    shift = 0
    bytes_read = 0
    while True:
        idx = offset + bytes_read
        if idx >= len(data):
            raise ValueError("Varint exceeds buffer length")
        byte = data[idx]
        value |= (byte & 0x7F) << shift
        bytes_read += 1
        if (byte & 0x80) == 0:
            break
        shift += 7
        if shift > 63:
            raise ValueError("Varint too large")

    return value, bytes_read


def _round_to_precision(value: float, precision: int = _ROUND_PRECISION) -> float:
    scale = 10**precision
    scaled = value * scale
    rounded = math.floor(scaled + 0.5) if scaled >= 0 else -math.floor(-scaled + 0.5)
    return rounded / scale


def compress_logprobs_delta(logprobs: Sequence[float]) -> list[float]:
    """
    Delta-encode logprob values while preserving precision.
    """
    if not logprobs:
        return []

    rounded = [_round_to_precision(float(lp)) for lp in logprobs]
    compressed: list[float] = [rounded[0]]
    for prev, current in zip(rounded, rounded[1:], strict=False):
        delta = _round_to_precision(prev - current)
        compressed.append(delta)
    return compressed


def decompress_logprobs_delta(compressed: Sequence[float]) -> list[float]:
    """
    Reconstruct logprob values from their delta representation.
    """
    if not compressed:
        return []

    logprobs = [float(compressed[0])]
    current = float(compressed[0])
    for delta in compressed[1:]:
        current = _round_to_precision(current - float(delta))
        logprobs.append(current)
    return logprobs


def pack_chunk(token_ids: Sequence[int], deltas: Sequence[float], primary_index: int) -> bytes:
    """
    Create the binary representation of a single logprob chunk.
    """
    if len(token_ids) != len(deltas):
        raise ValueError("Token IDs and deltas must have equal length")

    out = bytearray()
    out.extend(encode_uvarint(primary_index if primary_index >= 0 else 0))
    out.extend(encode_uvarint(len(token_ids)))

    for token_id in token_ids:
        out.extend(encode_uvarint(int(token_id)))

    for delta in deltas:
        millilog = int(round(float(delta) * _DELTA_SCALE))
        if millilog < -32768 or millilog > 32767:
            raise ValueError("Delta magnitude exceeds int16 bounds")
        out.extend(millilog.to_bytes(2, byteorder="little", signed=True))

    return bytes(out)


def compress_logprobs(logprobs: LogprobsDict) -> str:
    """
    Compress logprob payloads and return a base64-encoded gzip string.
    """
    pairs: list[tuple[list[int], list[float], int]] = []

    for content_item in logprobs.get("content", []):
        top_logprobs = content_item.get("top_logprobs") or []
        if not top_logprobs:
            continue

        logprob_vals: list[float] = []
        token_ids: list[int] = []
        for entry in top_logprobs:
            logprob = entry.get("logprob")
            if not isinstance(logprob, (float, int)):
                raise ValueError("Logprob entry missing numeric value")
            logprob_vals.append(float(logprob))

            if isinstance(entry.get("token_id"), int):
                token_ids.append(int(entry["token_id"]))
            else:
                token_ids.append(parse_token_id_from_logprobs_token_string(entry.get("token", "")))

        if not token_ids:
            continue

        rounded = compress_logprobs_delta(logprob_vals[: len(token_ids)])

        primary_index = -1
        primary_token = content_item.get("token")
        content_token_id = content_item.get("token_id")

        if isinstance(primary_token, str):
            for idx, entry in enumerate(top_logprobs):
                if entry.get("token") == primary_token:
                    primary_index = idx
                    break

        if primary_index < 0 and isinstance(content_token_id, int):
            for idx, entry in enumerate(top_logprobs):
                if entry.get("token_id") == content_token_id:
                    primary_index = idx
                    break

        pairs.append((token_ids, rounded, primary_index))

    full_binary = bytearray()
    full_binary.extend(encode_uvarint(len(pairs)))
    for tokens, deltas, primary_idx in pairs:
        chunk = pack_chunk(tokens, deltas, primary_idx)
        full_binary.extend(encode_uvarint(len(chunk)))
        full_binary.extend(chunk)

    compressed = gzip.compress(bytes(full_binary))
    return base64.b64encode(compressed).decode("ascii")


def decompress_logprobs_pairs(compressed_payload: str) -> list[tuple[list[int], list[float], int]]:
    """
    Decompress a payload into token/logprob pairs alongside the primary index.
    """
    if not compressed_payload:
        return []

    compressed_bytes = base64.b64decode(compressed_payload)
    binary = gzip.decompress(compressed_bytes)
    data = memoryview(binary)

    offset = 0
    num_chunks, consumed = decode_uvarint(data, offset)
    offset += consumed

    pairs: list[tuple[list[int], list[float], int]] = []

    for _ in range(num_chunks):
        chunk_len, consumed = decode_uvarint(data, offset)
        offset += consumed
        chunk = data[offset : offset + chunk_len]
        offset += chunk_len

        ptr = 0
        primary_index, consumed = decode_uvarint(chunk, ptr)
        ptr += consumed

        num_tokens, consumed = decode_uvarint(chunk, ptr)
        ptr += consumed

        token_ids: list[int] = []
        for _ in range(num_tokens):
            tok, consumed = decode_uvarint(chunk, ptr)
            ptr += consumed
            token_ids.append(tok)

        deltas: list[float] = []
        delta_bytes = chunk[ptr : ptr + num_tokens * 2].tobytes()
        if len(delta_bytes) != num_tokens * 2:
            raise ValueError("Delta section shorter than expected")

        for i in range(num_tokens):
            start = i * 2
            millilog = int.from_bytes(delta_bytes[start : start + 2], "little", signed=True)
            deltas.append(millilog / _DELTA_SCALE)

        logprob_vals = decompress_logprobs_delta(deltas)
        pairs.append((token_ids, logprob_vals, primary_index))

    return pairs


def decompress_logprobs(compressed_payload: str) -> LogprobsWithIdsDict:
    """
    Decompress payload into the OpenAI-style logprob structure with token ids.
    """
    pairs = decompress_logprobs_pairs(compressed_payload)
    content: list[LogprobContentWithIdsDict] = []

    for token_ids, logprob_vals, primary_index in pairs:
        top_logprobs: list[LogprobTopWithIdsDict] = []
        for token_id, logprob in zip(token_ids, logprob_vals, strict=False):
            top_logprobs.append({"token_id": token_id, "logprob": logprob})

        if not top_logprobs:
            continue

        prim_idx = primary_index if 0 <= primary_index < len(top_logprobs) else 0
        primary = top_logprobs[prim_idx]

        content.append(
            {
                "token_id": primary["token_id"],
                "logprob": primary["logprob"],
                "top_logprobs": top_logprobs,
            }
        )

    return {"content": content}


__all__ = [
    "INVALID_TOKEN_FALLBACK_ID",
    "LogprobsDict",
    "LogprobsWithIdsDict",
    "compress_logprobs",
    "decompress_logprobs",
    "decompress_logprobs_pairs",
    "parse_token_id_from_logprobs_token_string",
]
