"""One opponent turn's speculative replies, isolated from confirmed history."""
from __future__ import annotations

from collections import Counter
from itertools import zip_longest
from pathlib import Path
import queue
import threading
import time

from .jieqi_layout import PIECE_COUNTS, PIECE_ORDER, square_index
from .contracts import MoveSuggestion
from .engine_adapter import EngineAdapter, EngineCancelled, EngineTerminalPosition


def reply_positions(position, moves):
    """Cover known outcomes first, then interleave authorized reveal identities."""
    base = Counter(position.base_position().board)
    revealed = Counter(''.join(token[4:] for token in position.history))
    upper = position.side_to_move == 'w'
    pieces = [kind if upper else kind.lower() for kind in PIECE_ORDER]
    remaining = {p: PIECE_COUNTS[p.upper()] - base[p] - revealed[p] for p in pieces}
    pieces.sort(key=lambda p: -remaining[p])  # Stable ties follow PIECE_ORDER.
    branches = []
    ordered = sorted(dict.fromkeys(moves), key=lambda m: position.board[square_index(m[:2])] in 'Xx')
    for move in ordered:
        dark = position.board[square_index(move[:2])] in 'Xx'
        identities = [p for p in pieces if remaining[p] > 0] if dark else [None]
        branches.append([position.apply(move, identity) for identity in identities])
    for row in zip_longest(*branches):
        yield from (p for p in row if p is not None)


class ReplyPrecomputer:
    """A single worker and bounded in-memory cache; never calls Tk or a recorder."""

    def __init__(self, adapter_factory=EngineAdapter):
        self._factory = adapter_factory
        self._lock = threading.Lock()
        self._thread = None
        self._cancel = threading.Event()
        self._root_key = None
        self._generation = None
        self._completed = False
        self._cache: dict[tuple, MoveSuggestion] = {}
        self._events = queue.SimpleQueue()
        self._adapter = None
        self._adapter_context = None
        self._desired_context = None
        self._adapter_epoch = 0
        self._closed = False

    def _record(self, status, **details):
        self._events.put({'status': status, **details})

    def drain_events(self):
        while True:
            try:
                yield self._events.get_nowait()
            except queue.Empty:
                return

    def start(self, position, spec, root, fingerprint, *, generation=None):
        project_root = Path(root).resolve()
        with self._lock:
            if self._closed:
                return
            context = (fingerprint, generation, project_root, self._adapter_epoch)
            key = (position.position_hash, fingerprint, spec.budget_ms, context)
            self._desired_context = context
            if self._thread is not None and self._thread.is_alive():
                if key != self._root_key:
                    self._cancel.set()
                    self._cache.clear()
                return
            if key == self._root_key and self._completed:
                return
            if key != self._root_key:
                self._cache.clear()
            self._root_key, self._completed = key, False
            self._generation = generation
            self._cancel = cancel = threading.Event()
            self._thread = threading.Thread(target=self._run,
                args=(position, spec, root, fingerprint, key, cancel, generation, context),
                name='live-precompute', daemon=True)
            self._thread.start()

    def _run(self, position, spec, root, fingerprint, key, cancel, generation, context):
        with self._lock:
            adapter, self._adapter = self._adapter, None
            previous_context = self._adapter_context
        completed = False
        healthy = True
        started = time.monotonic()
        def record(status, **details):
            self._record(status, generation=generation, **details)
        record('started', root_hash=key[0], budget_ms=spec.budget_ms)
        try:
            reused = adapter is not None and previous_context == context and adapter.can_reuse
            if not reused:
                if adapter is not None:
                    adapter.close()
                adapter = self._factory(spec, root, cancel_event=cancel, reuse_on_cancel=True)
            prepared_at = time.monotonic()
            record('prepared', root_hash=key[0], reused=reused,
                   prepare_ms=(prepared_at-started)*1000)
            moves = adapter.rank_opponent_moves(position, limit=6, budget_ms=800, cancel_event=cancel)
            branches = list(reply_positions(position, moves))
            record('ranked', root_hash=key[0], moves=moves, branches=len(branches),
                   ranking_ms=(time.monotonic()-prepared_at)*1000,
                   candidate_limit=6, ranking_budget_ms=800)
            for after in branches:
                if cancel.is_set():
                    raise EngineCancelled('Precomputation cancelled')
                cache_key = (after.position_hash, fingerprint, spec.budget_ms)
                with self._lock:
                    if cache_key in self._cache:
                        continue
                try:
                    suggestion = adapter.suggest(after, budget_ms=spec.budget_ms, cancel_event=cancel)
                except EngineTerminalPosition:
                    continue
                # The whole search and asset checks must have completed before
                # publication. A late result cannot resurrect an invalidated round.
                with self._lock:
                    if cancel.is_set() or self._root_key != key:
                        raise EngineCancelled('Precomputation superseded')
                    self._cache[cache_key] = suggestion
                record('cached', root_hash=key[0], position_hash=after.position_hash,
                    token=after.history[-1], search_ms=suggestion.elapsed_ms)
            completed = True
        except EngineCancelled:
            pass
        except EngineTerminalPosition:
            completed = True
            record('terminal', root_hash=key[0])
        except Exception as error:
            # An optional search failure leaves the foreground path available.
            completed = True
            healthy = False
            record('failed', root_hash=key[0], detail=str(error))
        finally:
            with self._lock:
                retain = (adapter is not None and healthy and adapter.can_reuse
                          and not self._closed and self._desired_context == context)
                if retain:
                    self._adapter, self._adapter_context = adapter, context
                if self._root_key == key and self._cancel is cancel:
                    self._completed = completed
            if adapter is not None and not retain:
                adapter.close()
            record('stopped', root_hash=key[0], completed=completed,
                         elapsed_ms=(time.monotonic()-started)*1000)

    def stop(self, reason, *, clear=True, release=False):
        """Signal cancellation immediately; the caller never waits for a search."""
        with self._lock:
            if self._root_key is not None and not self._cancel.is_set():
                self._record('cancelled', root_hash=self._root_key[0], reason=reason,
                             generation=self._generation)
            self._cancel.set()
            if clear:
                self._cache.clear()
                self._root_key = None
                self._completed = False
            if release:
                self._adapter_epoch += 1
                self._desired_context = None
                adapter, self._adapter = self._adapter, None
                if adapter is not None:
                    # An idle engine can be disposed without blocking Tk. An
                    # active worker sees desired_context=None in its finally.
                    self._thread = threading.Thread(target=adapter.close,
                        name='live-precompute-close', daemon=True)
                    self._thread.start()

    def take(self, position, fingerprint, budget_ms):
        with self._lock:
            self._cancel.set()
            suggestion = self._cache.get((position.position_hash, fingerprint, budget_ms))
            self._cache.clear()
            self._root_key, self._completed = None, False
        self._record('hit' if suggestion else 'miss', position_hash=position.position_hash,
                     generation=self._generation)
        return suggestion

    def close(self):
        with self._lock:
            self._closed = True
        self.stop('application_closing', clear=True, release=True)
        if self._thread is not None:
            self._thread.join(timeout=2)
