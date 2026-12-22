"""Prefix hashing and the router's view of each replica's KV cache.

Inference engines with automatic prefix caching (paged attention with hashed blocks)
reuse the KV state of any prompt prefix they have already computed, block by block. A
block's identity is a hash chained over every token before it, so two prompts share a
cached block only if they agree on the whole prefix up to that block. The KV state
also depends on the weights, so the chain is rooted in the model *and* the adapter: a
system prompt cached under one LoRA adapter is useless to another.

The router never sees the engine's tokenizer. For HTTP traffic it hashes fixed-size
character chunks of the canonical prompt instead. Those hashes do not match the
engine's, and they do not need to: the router only uses them to predict which replica
already holds a prefix, and equal prompts produce equal chunk hashes.
"""
from __future__ import annotations

import hashlib
import json
import struct
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

BLOCK_TOKENS = 16
CHARS_PER_TOKEN = 4
CHARS_PER_BLOCK = BLOCK_TOKENS * CHARS_PER_TOKEN


def _digest(parent: int, payload: bytes) -> int:
    h = hashlib.blake2b(digest_size=8)
    h.update(parent.to_bytes(8, "little"))
    h.update(payload)
    return int.from_bytes(h.digest(), "little")


def root_hash(model: str, adapter: str | None) -> int:
    return _digest(0, f"{model}\x00{adapter or ''}".encode())


def blocks_from_segments(
    root: int, segments: Sequence[tuple[int, int]], block_tokens: int = BLOCK_TOKENS
) -> tuple[int, ...]:
    """Hash a synthetic prompt made of ``(segment_id, length)`` pieces.

    Segment ids stand in for token content: two prompts that list the same segments in
    the same order are token-identical, so their block hashes agree exactly as an
    engine's would. Only full blocks are hashed; the trailing partial block is never
    cached by an engine either.
    """
    out: list[int] = []
    parent = root
    pieces: list[tuple[int, int, int]] = []
    filled = 0
    for seg_id, length in segments:
        offset = 0
        while offset < length:
            take = min(length - offset, block_tokens - filled)
            pieces.append((seg_id, offset, offset + take))
            offset += take
            filled += take
            if filled == block_tokens:
                payload = b"".join(struct.pack("<qii", *p) for p in pieces)
                parent = _digest(parent, payload)
                out.append(parent)
                pieces = []
                filled = 0
    return tuple(out)


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // CHARS_PER_TOKEN)


def canonical_prompt(messages: Iterable[Mapping[str, Any]]) -> str:
    """Render chat messages as one string, stable across key order and whitespace."""
    parts: list[str] = []
    for m in messages:
        content = m.get("content", "")
        if not isinstance(content, str):
            content = json.dumps(content, sort_keys=True, separators=(",", ":"))
        parts.append(f"<|{m.get('role', 'user')}|>{content}")
    return "".join(parts)


def blocks_from_text(root: int, text: str,
                     chars_per_block: int = CHARS_PER_BLOCK) -> tuple[int, ...]:
    out: list[int] = []
    parent = root
    data = text.encode("utf-8", "surrogatepass")
    for start in range(0, len(data) - chars_per_block + 1, chars_per_block):
        parent = _digest(parent, data[start : start + chars_per_block])
        out.append(parent)
    return tuple(out)


class PrefixIndex:
    """What the router believes one replica holds in its prefix cache.

    In ``approx`` mode the router records every prefix it sends to the replica and
    forgets the least recently used blocks beyond the replica's cache size: a model of
    the engine's own LRU eviction. In ``precise`` mode the engine reports the blocks it
    stores and evicts (vLLM publishes these as KV-cache events), so the index is exact
    and ``capacity`` is ignored.
    """

    def __init__(self, capacity: int | None) -> None:
        self.capacity = capacity
        self._blocks: OrderedDict[int, None] = OrderedDict()

    def __len__(self) -> int:
        return len(self._blocks)

    def match(self, blocks: Sequence[int]) -> int:
        """Number of leading blocks present."""
        n = 0
        for b in blocks:
            if b not in self._blocks:
                break
            n += 1
        return n

    def touch(self, blocks: Iterable[int]) -> None:
        """Record that a request with these blocks was routed here (approx mode)."""
        for b in blocks:
            self._blocks[b] = None
            self._blocks.move_to_end(b)
        if self.capacity is not None:
            while len(self._blocks) > self.capacity:
                self._blocks.popitem(last=False)

    def stored(self, blocks: Iterable[int]) -> None:
        for b in blocks:
            self._blocks[b] = None

    def removed(self, blocks: Iterable[int]) -> None:
        for b in blocks:
            self._blocks.pop(b, None)

    def clear(self) -> None:
        self._blocks.clear()
