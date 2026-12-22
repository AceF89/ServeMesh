"""A simulated LLM inference engine.

The model follows how modern serving engines (vLLM, SGLang, TGI) actually spend GPU
time, because that is what a router has to predict:

* **Continuous batching.** Every engine step runs one forward pass over all running
  sequences: each decoding sequence gains one token and waiting prompts are prefilled
  in chunks, up to a token budget per step (chunked prefill).
* **Step cost.** A step costs a fixed overhead, plus a cost per prefilled token, plus a
  cost per decoding sequence. Long prefills therefore slow down every stream that
  shares the step, which is why time per output token rises under load.
* **Paged KV cache with automatic prefix caching.** KV memory is a fixed pool of
  blocks. Full prompt blocks are hashed and kept after a request finishes; a later
  request with the same prefix reuses them and skips that part of the prefill. Unused
  cached blocks are evicted least recently used first.
* **Preemption.** When decoding needs a block and none is free, the newest running
  sequence is preempted and recomputed later, as in vLLM's recompute mode.
* **LoRA adapters.** Only ``max_loras`` adapters fit on the GPU at once; loading another
  one stalls the step, and an adapter cannot be evicted while a sequence uses it.

Time comes from the event loop, so under ``clock.run_virtual`` an hour of traffic
simulates in seconds, and under a normal loop the same engine serves real HTTP.
"""
from __future__ import annotations

import asyncio
import contextlib
import math
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, fields
from typing import Any

from .types import Event, ReplicaError, Request

BlockCallback = Callable[[list[int]], None]


@dataclass(frozen=True)
class EngineProfile:
    """Capacity and cost model of one replica (one GPU or one tensor-parallel group).

    The defaults approximate an 8B-parameter model in 16-bit weights on a single
    48 GB-class accelerator: about 10k prefill tokens/s, 131k tokens of KV cache (8,192
    blocks of 16), and 60 to 150 ms between tokens at a batch of 64 to 128 when a
    prefill chunk shares the step.
    """

    block_tokens: int = 16
    kv_blocks: int = 8192
    max_num_seqs: int = 128
    max_batched_tokens: int = 1024
    step_base_s: float = 0.006
    prefill_s_per_token: float = 0.0001
    decode_s_per_seq: float = 0.0003
    max_loras: int = 4
    lora_load_s: float = 0.25
    cold_start_s: float = 90.0

    def step_time(self, prefill_tokens: int, decode_seqs: int, lora_loads: int = 0) -> float:
        return (
            self.step_base_s
            + prefill_tokens * self.prefill_s_per_token
            + decode_seqs * self.decode_s_per_seq
            + lora_loads * self.lora_load_s
        )

    @property
    def prefill_tokens_per_s(self) -> float:
        return 1.0 / self.prefill_s_per_token

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> EngineProfile:
        if not data:
            return cls()
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown engine profile fields: {sorted(unknown)}")
        return cls(**data)


class KVCache:
    """Block accounting with hashed, reference-counted, LRU-evictable prefix blocks."""

    def __init__(
        self,
        total: int,
        on_stored: BlockCallback | None = None,
        on_removed: BlockCallback | None = None,
    ) -> None:
        self.total = total
        self.private = 0
        self.ref: dict[int, int] = {}
        self.lru: OrderedDict[int, None] = OrderedDict()
        self._on_stored = on_stored
        self._on_removed = on_removed

    @property
    def free(self) -> int:
        return self.total - self.private - len(self.ref)

    def available(self) -> int:
        return self.free + len(self.lru)

    def used_fraction(self) -> float:
        return (self.private + len(self.ref) - len(self.lru)) / self.total

    def match(self, hashes: Iterable[int]) -> int:
        n = 0
        for h in hashes:
            if h not in self.ref:
                break
            n += 1
        return n

    def acquire(self, hashes: Iterable[int]) -> None:
        for h in hashes:
            if self.ref[h] == 0:
                del self.lru[h]
            self.ref[h] += 1

    def release_cached(self, hashes: Iterable[int]) -> None:
        for h in hashes:
            self.ref[h] -= 1
            if self.ref[h] == 0:
                self.lru[h] = None

    def alloc_private(self, n: int) -> None:
        if n > self.available():
            raise RuntimeError("KV cache overcommitted")
        evicted: list[int] = []
        while self.free < n:
            h, _ = self.lru.popitem(last=False)
            del self.ref[h]
            evicted.append(h)
        self.private += n
        if evicted and self._on_removed:
            self._on_removed(evicted)

    def release_private(self, n: int) -> None:
        self.private -= n

    def promote(self, h: int) -> None:
        """A private block now holds the KV of prompt block ``h``: make it shareable."""
        self.private -= 1
        if h in self.ref:
            # Another sequence computed the same block concurrently: share theirs.
            if self.ref[h] == 0:
                del self.lru[h]
            self.ref[h] += 1
            return
        self.ref[h] = 1
        if self._on_stored:
            self._on_stored([h])

    def clear(self) -> None:
        removed = list(self.ref)
        self.ref.clear()
        self.lru.clear()
        self.private = 0
        if removed and self._on_removed:
            self._on_removed(removed)


@dataclass(eq=False)
class Seq:
    req: Request
    target_output: int
    order: int
    stream_tokens: bool = False
    out: asyncio.Queue[Event | BaseException] = field(default_factory=asyncio.Queue)
    cached: list[int] = field(default_factory=list)
    private: int = 0
    need: int = 0
    computed: int = 0
    decoded: int = 0
    generated: int = 0
    first_sent: bool = False
    admitted_once: bool = False
    hit_tokens: int = 0
    done: bool = False

    def blocks_held(self) -> int:
        return len(self.cached) + self.private


@dataclass
class EngineStats:
    busy_s: float = 0.0
    steps: int = 0
    prompt_tokens: int = 0
    prefill_tokens: int = 0
    hit_tokens: int = 0
    generated_tokens: int = 0
    preemptions: int = 0
    lora_loads: int = 0
    finished: int = 0


class Engine:
    def __init__(
        self,
        profile: EngineProfile | None = None,
        *,
        on_stored: BlockCallback | None = None,
        on_removed: BlockCallback | None = None,
        default_output_tokens: int = 128,
    ) -> None:
        self.p = profile or EngineProfile()
        self.kv = KVCache(self.p.kv_blocks, on_stored, on_removed)
        self.waiting: deque[Seq] = deque()
        self.running: list[Seq] = []
        self.loras: OrderedDict[str, None] = OrderedDict()
        self.stats = EngineStats()
        self.default_output_tokens = default_output_tokens
        self._order = 0
        self._wake: asyncio.Event | None = None
        self._task: asyncio.Task[None] | None = None

    # -- public API ---------------------------------------------------------------

    def submit(self, req: Request, *, stream_tokens: bool = False) -> Seq:
        if self._task is None or self._task.done():
            self._wake = asyncio.Event()
            self._task = asyncio.get_running_loop().create_task(self._loop())
        target = req.output_tokens or min(req.max_tokens, self.default_output_tokens)
        self._order += 1
        seq = Seq(req=req, target_output=max(1, target), order=self._order,
                  stream_tokens=stream_tokens)
        seq.need = req.prompt_tokens
        self.stats.prompt_tokens += req.prompt_tokens
        if math.ceil(seq.need / self.p.block_tokens) > self._admit_limit():
            seq.out.put_nowait(ReplicaError("prompt does not fit in the KV cache"))
            seq.done = True
            return seq
        self.waiting.append(seq)
        assert self._wake is not None
        self._wake.set()
        return seq

    def abort(self, seq: Seq) -> None:
        if seq.done:
            return
        seq.done = True
        if seq in self.running:
            self.running.remove(seq)
            self._release(seq)
        else:
            with contextlib.suppress(ValueError):
                self.waiting.remove(seq)

    def fail_all(self, exc: BaseException) -> None:
        for seq in [*self.running, *self.waiting]:
            seq.out.put_nowait(exc)
            self.abort(seq)

    def reset_cache(self) -> None:
        """Drop all cached prefixes (a restart). Running work must have been failed first."""
        self.kv.clear()
        self.loras.clear()

    async def close(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    @property
    def load(self) -> dict[str, Any]:
        return {
            "running": len(self.running),
            "waiting": len(self.waiting),
            "kv_used": round(self.kv.used_fraction(), 4),
            "loras": list(self.loras),
        }

    # -- scheduling -----------------------------------------------------------------

    def _admit_limit(self) -> int:
        return self.p.kv_blocks - self._watermark()

    def _watermark(self) -> int:
        return max(1, self.p.kv_blocks // 100)

    def _release(self, seq: Seq) -> None:
        self.kv.release_cached(seq.cached)
        self.kv.release_private(seq.private)
        seq.cached = []
        seq.private = 0

    def _grow(self, seq: Seq, tokens: int) -> bool:
        missing = math.ceil(tokens / self.p.block_tokens) - seq.blocks_held()
        if missing <= 0:
            return True
        if self.kv.available() < missing:
            return False
        self.kv.alloc_private(missing)
        seq.private += missing
        return True

    def _preempt(self, seq: Seq) -> None:
        self.running.remove(seq)
        self._release(seq)
        seq.need = seq.req.prompt_tokens + seq.generated
        seq.computed = 0
        seq.decoded = 0
        self.waiting.appendleft(seq)
        self.stats.preemptions += 1

    def _lora_ready(self, adapter: str | None) -> tuple[bool, int]:
        """Whether ``adapter`` can run now, and how many loads that costs."""
        if adapter is None:
            return True, 0
        if adapter in self.loras:
            self.loras.move_to_end(adapter)
            return True, 0
        if len(self.loras) >= self.p.max_loras:
            in_use = {s.req.adapter for s in self.running}
            victim = next((a for a in self.loras if a not in in_use), None)
            if victim is None:
                return False, 0
            del self.loras[victim]
        self.loras[adapter] = None
        self.stats.lora_loads += 1
        return True, 1

    def _try_admit(self, seq: Seq) -> bool:
        bt = self.p.block_tokens
        blocks = seq.req.blocks
        k = min(self.kv.match(blocks), (seq.need - 1) // bt)
        prefix = list(blocks[:k])
        self.kv.acquire(prefix)
        missing = math.ceil(seq.need / bt) - k
        if self.kv.available() < missing + self._watermark():
            self.kv.release_cached(prefix)
            return False
        self.kv.alloc_private(missing)
        seq.cached = prefix
        seq.private = missing
        seq.computed = k * bt
        if not seq.admitted_once:
            seq.admitted_once = True
            seq.hit_tokens = k * bt
            self.stats.hit_tokens += k * bt
        return True

    def _schedule(self) -> tuple[list[tuple[Seq, int]], list[Seq], int]:
        p = self.p
        decode: list[Seq] = []
        for seq in sorted(self.running, key=lambda s: s.order):
            if seq not in self.running or seq.computed < seq.need:
                continue
            while not self._grow(seq, seq.need + seq.decoded + 1):
                victim = max(self.running, key=lambda s: s.order)
                self._preempt(victim)
                if victim is seq:
                    break
            if seq in self.running:
                decode.append(seq)
        budget = p.max_batched_tokens - len(decode)
        prefill: list[tuple[Seq, int]] = []
        for seq in sorted(self.running, key=lambda s: s.order):
            if budget <= 0:
                break
            if seq.computed < seq.need:
                chunk = min(seq.need - seq.computed, budget)
                prefill.append((seq, chunk))
                budget -= chunk
        loads = 0
        skipped: list[Seq] = []
        while self.waiting and budget > 0 and len(self.running) < p.max_num_seqs:
            seq = self.waiting.popleft()
            ok, cost = self._lora_ready(seq.req.adapter)
            if not ok:
                skipped.append(seq)
                continue
            if not self._try_admit(seq):
                self.waiting.appendleft(seq)
                break
            loads += cost
            self.running.append(seq)
            chunk = min(seq.need - seq.computed, budget)
            prefill.append((seq, chunk))
            budget -= chunk
        self.waiting.extendleft(reversed(skipped))
        return prefill, decode, loads

    async def _loop(self) -> None:
        assert self._wake is not None
        while True:
            if not self.running and not self.waiting:
                self._wake.clear()
                await self._wake.wait()
                continue
            prefill, decode, loads = self._schedule()
            if not prefill and not decode:
                # Waiting work that cannot be admitted while nothing runs can only be
                # blocked on adapters held by nothing, which _lora_ready rules out, or
                # on a prompt larger than the cache, which submit() rejects.
                self._wake.clear()
                await self._wake.wait()
                continue
            n_prefill = sum(c for _, c in prefill)
            dt = self.p.step_time(n_prefill, len(decode), loads)
            self.stats.busy_s += dt
            self.stats.steps += 1
            await asyncio.sleep(dt)
            self._apply(prefill, decode)

    def _emit_token(self, seq: Seq) -> None:
        seq.generated += 1
        self.stats.generated_tokens += 1
        if not seq.first_sent:
            seq.first_sent = True
            seq.out.put_nowait(Event("first", cached_tokens=seq.hit_tokens))
        elif seq.stream_tokens:
            seq.out.put_nowait(Event("chunk"))

    def _apply(self, prefill: list[tuple[Seq, int]], decode: list[Seq]) -> None:
        bt = self.p.block_tokens
        for seq, chunk in prefill:
            if seq.done or seq not in self.running:
                continue
            seq.computed += chunk
            self.stats.prefill_tokens += chunk
            prompt_blocks = seq.req.blocks
            while (
                len(seq.cached) < len(prompt_blocks)
                and (len(seq.cached) + 1) * bt <= seq.computed
                and seq.private > 0
            ):
                self.kv.promote(prompt_blocks[len(seq.cached)])
                seq.cached.append(prompt_blocks[len(seq.cached)])
                seq.private -= 1
            if seq.computed >= seq.need:
                self._emit_token(seq)
        for seq in decode:
            if seq.done or seq not in self.running:
                continue
            seq.decoded += 1
            self._emit_token(seq)
        for seq in [s for s in self.running if s.generated >= s.target_output]:
            self.running.remove(seq)
            self._release(seq)
            seq.done = True
            self.stats.finished += 1
            seq.out.put_nowait(Event("done", cached_tokens=seq.hit_tokens,
                                     output_tokens=seq.generated))
