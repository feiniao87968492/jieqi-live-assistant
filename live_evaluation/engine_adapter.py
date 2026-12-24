"""Bounded, cancellable UCI recommendations from authorized observations only.

Every rules query owns its subprocess. Background adapters can drain a cancelled
search and retain their engine; unresponsive engines are killed within a bound.
"""

from __future__ import annotations

from collections import deque
import math
from pathlib import Path
import re
import subprocess
import threading
import time
from typing import Callable, TYPE_CHECKING

from .jieqi_layout import START_FEN
from .uci_info import last_full_info
from .candidates import CandidateSpec
from .contracts import MoveSuggestion, require_move

if TYPE_CHECKING:
    from .observed_state import ObservedPosition


class EngineAdapterError(RuntimeError):
    pass


class EngineCancelled(EngineAdapterError):
    pass


class EngineTimeout(EngineAdapterError):
    pass


class EngineTerminalPosition(EngineAdapterError):
    """The rules referee adjudicated the current position; no move may follow."""

    def __init__(self, judge: str, side_to_move: str, legal_moves: list[str]):
        self.judge = judge
        self.side_to_move = side_to_move
        self.legal_moves = tuple(legal_moves)
        super().__init__(f"Rules referee adjudicated terminal position: {judge} ({side_to_move})")


def _check(deadline: float, cancelled: Callable[[], bool]) -> None:
    if cancelled():
        raise EngineCancelled("Model operation cancelled")
    if time.monotonic() >= deadline:
        raise EngineTimeout("Model operation exceeded its deadline")


class _LineProcess:
    """A small bounded stdout reader, shared by UCI and the rules oracle."""

    def __init__(self, command: list[str], root: Path):
        try:
            self.proc = subprocess.Popen(command, cwd=str(root), stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         text=True, encoding="utf-8", errors="replace", bufsize=1,
                                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as exc:
            raise EngineAdapterError(f"Cannot start {command[0]}: {exc}") from exc
        self._cv = threading.Condition()
        self._lines: deque[tuple[int, str]] = deque(maxlen=4096)
        self._sequence = 0
        self._done = False
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self) -> None:
        try:
            assert self.proc.stdout is not None
            for raw in self.proc.stdout:
                with self._cv:
                    self._lines.append((self._sequence, raw.rstrip("\r\n")))
                    self._sequence += 1
                    self._cv.notify_all()
        finally:
            with self._cv:
                self._done = True
                self._cv.notify_all()

    def mark(self) -> int:
        with self._cv:
            return self._sequence

    def send(self, command: str) -> None:
        if any(char in command for char in "\r\n\0"):
            raise EngineAdapterError("Protocol commands must contain exactly one line")
        if self.proc.poll() is not None:
            raise EngineAdapterError(f"Engine exited with code {self.proc.returncode}")
        try:
            assert self.proc.stdin is not None
            self.proc.stdin.write(command + "\n")
            self.proc.stdin.flush()
        except (OSError, ValueError) as exc:
            raise EngineAdapterError("Engine input closed") from exc

    def wait(self, start: int, predicate: Callable[[str], bool], deadline: float,
             cancelled: Callable[[], bool]) -> tuple[str, list[str]]:
        cursor = start
        window: deque[str] = deque(maxlen=4096)
        with self._cv:
            while True:
                _check(deadline, cancelled)
                for sequence, line in self._lines:
                    if sequence < cursor:
                        continue
                    cursor = sequence + 1
                    window.append(line)
                    if predicate(line):
                        return line, list(window)
                if self._done:
                    raise EngineAdapterError(f"Engine closed its output (exit={self.proc.poll()})")
                self._cv.wait(min(0.02, max(0.001, deadline - time.monotonic())))

    def close(self) -> None:
        # Deliberately bounded: broken engines need not honor stop or quit.
        if self.proc.poll() is None:
            try:
                self.proc.kill()
            except OSError:
                pass
        try:
            self.proc.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            pass
        self._reader.join(timeout=0.5)
        for stream in (self.proc.stdin, self.proc.stdout):
            try:
                if stream is not None:
                    stream.close()
            except (OSError, ValueError):
                pass


def _option_definitions(window: list[str]) -> dict[str, tuple[str, str, str]]:
    definitions = {}
    for line in window:
        match = re.fullmatch(r"option name (.+?) type (\S+)(.*)", line)
        if match:
            name, kind, suffix = match.groups()
            definitions[name.casefold()] = (name, kind, suffix)
    return definitions


def _option_command(name: str, value: str, definitions: dict) -> str:
    definition = definitions.get(name.casefold())
    if definition is None:
        raise EngineAdapterError(f"Candidate does not advertise UCI option {name}")
    advertised, kind, suffix = definition
    if kind == "spin":
        try:
            number = int(value)
        except ValueError as exc:
            raise EngineAdapterError(f"UCI option {name} requires an integer") from exc
        for bound, comparison in (("min", lambda x, y: x < y), ("max", lambda x, y: x > y)):
            match = re.search(rf"\b{bound} (-?\d+)", suffix)
            if match and comparison(number, int(match.group(1))):
                raise EngineAdapterError(f"UCI option {name} is outside its advertised range")
    elif kind == "check" and value.casefold() not in {"true", "false"}:
        raise EngineAdapterError(f"UCI option {name} requires true or false")
    elif kind == "combo":
        variants = re.findall(r"\bvar (.*?)(?= var |$)", suffix)
        if variants and value not in variants:
            raise EngineAdapterError(f"UCI option {name} is outside its advertised choices")
    elif kind not in {"spin", "check", "combo", "string", "button"}:
        raise EngineAdapterError(f"Unsupported UCI option type {kind}")
    return "setoption name " + advertised + ("" if kind == "button" else " value " + value)


def _fen_board(fen: str) -> tuple[str, ...]:
    try:
        ranks = []
        for rank in fen.split()[0].split("/"):
            row = tuple(char for token in rank for char in ("." * int(token) if token.isdigit() else token))
            if len(row) != 9 or any(char not in ".XxRNBAKCP rnbakcp".replace(" ", "") for char in row):
                raise ValueError("Bad FEN rank")
            ranks.append(row)
        if len(ranks) != 10:
            raise ValueError("Bad FEN height")
        return tuple(char for row in reversed(ranks) for char in row)
    except (ValueError, IndexError) as exc:
        raise EngineAdapterError("Rules oracle returned a malformed board") from exc


class EngineAdapter:
    """One verified candidate. Construct this adapter on a worker, not the UI."""

    def __init__(self, spec: CandidateSpec, root: Path,
                 cancel_event: threading.Event | None = None, *, reuse_on_cancel: bool = False):
        self.spec = spec
        self.root = Path(root).resolve()
        self.frozen_fingerprint = spec.fingerprint()
        self._shutdown = threading.Event()
        self._reuse_on_cancel = reuse_on_cancel
        self._lock = threading.Lock()
        self._engine: _LineProcess | None = None
        self._oracle = spec.oracle or self.root / "runtime/rules_oracle.exe"
        self._active_oracles: set[_LineProcess] = set()
        self._oracles_lock = threading.Lock()
        try:
            self._prepare(time.monotonic() + 20.0, self._cancelled(cancel_event))
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()

    def _cancelled(self, event: threading.Event | None = None) -> Callable[[], bool]:
        return lambda: self._shutdown.is_set() or (event is not None and event.is_set())

    def _check_open(self):
        if self._shutdown.is_set():
            raise EngineAdapterError("Engine adapter is closed")

    @property
    def can_reuse(self) -> bool:
        engine = self._engine
        return (not self._shutdown.is_set() and engine is not None
                and engine.proc.poll() is None)

    def _prepare(self, deadline: float, cancelled: Callable[[], bool]):
        _check(deadline, cancelled)
        self._engine = engine = _LineProcess([str(self.spec.engine), *self.spec.arguments], self.root)
        cursor = engine.mark()
        engine.send("uci")
        _, window = engine.wait(cursor, lambda line: line == "uciok", deadline, cancelled)
        definitions = _option_definitions(window)
        self._options = definitions
        for name, value in self.spec.options.items():
            engine.send(_option_command(name, value, definitions))
        engine.send(_option_command("EvalFile", self.spec.nnue.as_posix(), definitions))
        cursor = engine.mark()
        engine.send("isready")
        _, window = engine.wait(cursor, lambda line: line == "readyok", deadline, cancelled)
        errors = [line for line in window if line.startswith("No such option:") or "command failed:" in line]
        if errors:
            raise EngineAdapterError(errors[0])
        # NNUE loading occurs on go, not isready. Pay this cost before any
        # timed live recommendation and catch network failures while preparing.
        cursor = engine.mark()
        engine.send("position fen " + START_FEN)
        engine.send("go movetime 1")
        line, window = engine.wait(cursor, lambda item: item.startswith("bestmove "), deadline, cancelled)
        if any("command failed:" in item for item in window) or len(line.split()) < 2 or line.split()[1] in {"0000", "(none)"}:
            raise EngineAdapterError("Candidate failed its startup network/search warmup")
        engine.send("ucinewgame")

    def close(self) -> None:
        self._shutdown.set()
        engine, self._engine = self._engine, None
        if engine is not None:
            engine.close()
        with self._oracles_lock:
            active = list(self._active_oracles)
        for oracle in active:
            oracle.close()

    def _legal_moves(self, position: ObservedPosition, deadline: float,
                     cancelled: Callable[[], bool]) -> tuple[list[str], str]:
        self._check_open()
        _check(deadline, cancelled)
        # A caller can construct the dataclass directly, so validate permissions
        # by replaying tokens before they reach either external process.
        from .observed_state import ObservedPosition, ObservationError
        try:
            reconstructed = ObservedPosition(tuple(position.board), position.side_to_move,
                position.viewer, base_fen=getattr(position, 'base_fen', None)).base_position()
            for token in position.history:
                _check(deadline, cancelled)
                reconstructed = reconstructed.apply_token(token)
            if reconstructed.board != tuple(position.board) or reconstructed.side_to_move != position.side_to_move:
                raise ObservationError("Board disagrees with authorized history")
        except (ObservationError, TypeError, AttributeError) as exc:
            raise EngineAdapterError("Invalid authorized observation: " + str(exc)) from exc
        if not self._oracle.is_file():
            raise EngineAdapterError(f"Rules oracle missing: {self._oracle}. Build it with python engine/build_oracle.py before live use")
        # Only the acting viewer's authorized tokens are sent. No true layout.
        command = reconstructed.oracle_command()
        oracle = _LineProcess([str(self._oracle), *self.spec.oracle_arguments], self.root)
        with self._oracles_lock:
            self._active_oracles.add(oracle)
        try:
            cursor = oracle.mark()
            oracle.send(command)
            _, lines = oracle.wait(cursor, lambda line: line == ".", deadline, cancelled)
            fields: dict[str, str] = {}
            for line in lines:
                key, _, value = line.partition(" ")
                if key == "error":
                    raise EngineAdapterError("Rules oracle rejected observed history: " + value)
                if key in {"fen", "side", "legal", "judge"}:
                    fields[key] = value
            if any(field not in fields for field in ("fen", "side", "legal", "judge")):
                raise EngineAdapterError("Rules oracle returned incomplete fields")
            if fields["side"] != position.side_to_move or _fen_board(fields["fen"]) != tuple(position.board):
                raise EngineAdapterError("Observed board or side disagrees with authorized move history")
            legal = fields["legal"].split()
            judge = fields['judge']
            if judge not in {'none','draw','stm_loss','stm_win'}:
                raise EngineAdapterError('Rules oracle returned an unknown terminal judgment')
            if len(set(legal)) != len(legal):
                raise EngineAdapterError("Rules oracle returned duplicate legal moves")
            try:
                for move in legal:
                    require_move(move)
            except ValueError as exc:
                raise EngineAdapterError("Rules oracle returned malformed moves") from exc
            return legal, judge
        finally:
            oracle.close()
            with self._oracles_lock:
                self._active_oracles.discard(oracle)

    def legal_moves(self, position: ObservedPosition, timeout_s: float = 5) -> list[str]:
        self._check_open()
        if isinstance(timeout_s, bool) or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise EngineAdapterError("Rules timeout must be positive and finite")
        legal, judge = self._legal_moves(position, time.monotonic() + timeout_s, self._cancelled())
        if judge!='none':
            raise EngineTerminalPosition(judge,position.side_to_move,legal)
        return legal

    def adjudicate(self, position: ObservedPosition, timeout_s: float=5) -> dict:
        """Read available moves and the independent chasing-rule adjudication."""
        self._check_open()
        if isinstance(timeout_s,bool) or not math.isfinite(timeout_s) or timeout_s<=0:
            raise EngineAdapterError('Rules timeout must be positive and finite')
        legal,judge=self._legal_moves(position,time.monotonic()+timeout_s,self._cancelled())
        return {'legal_moves':legal,'judge':judge,'side_to_move':position.side_to_move}

    def suggest(self, position: ObservedPosition, budget_ms: int | None = None,
                cancel_event: threading.Event | None = None) -> MoveSuggestion:
        if position.side_to_move != position.viewer:
            raise EngineAdapterError("Only request a recommendation on our turn")
        return self._search(position, budget_ms, cancel_event)

    def rank_opponent_moves(self, position: ObservedPosition, limit: int = 3,
                            budget_ms: int = 1000,
                            cancel_event: threading.Event | None = None) -> list[str]:
        """Rank legal root moves from our unchanged information set, not a new viewer."""
        if position.side_to_move == position.viewer:
            raise EngineAdapterError('Opponent ranking requires the opponent turn')
        if type(limit) is not int or not 1 <= limit <= 6:
            raise EngineAdapterError('Opponent ranking limit must be from 1 to 6')
        result = self._search(position, budget_ms, cancel_event, multipv=limit)
        return result.info['ranked_moves']

    def _search(self, position, budget_ms, cancel_event, *, multipv=None):
        self._check_open()
        budget = self.spec.budget_ms if budget_ms is None else budget_ms
        if type(budget) is not int or not 1 <= budget <= 60_000:
            raise EngineAdapterError("Suggestion budget must be an integer from 1 to 60000 ms")
        started = time.monotonic()
        deadline = started + budget / 1000.0
        cancelled = self._cancelled(cancel_event)
        while not self._lock.acquire(blocking=False):
            _check(deadline, cancelled)
            time.sleep(0.01)
        reusable = self.can_reuse
        searching = False
        ready_cursor = None
        try:
            _check(deadline, cancelled)
            verify_started = time.monotonic()
            self.spec.fingerprint()
            verify_ms = (time.monotonic() - verify_started) * 1000
            _check(deadline, cancelled)
            legal,judge = self._legal_moves(position, deadline, cancelled)
            if judge!='none':
                raise EngineTerminalPosition(judge,position.side_to_move,legal)
            if not legal:
                raise EngineAdapterError("No legal move; confirm the platform result")
            if self._engine is None:
                self._prepare(deadline, cancelled)
            reusable = True
            engine = self._engine
            assert engine is not None
            if multipv is not None:
                engine.send(_option_command('MultiPV', str(min(multipv, len(legal))), self._options))
            cursor = engine.mark()
            engine.send("isready")
            ready_cursor = cursor
            engine.wait(cursor, lambda line: line == "readyok", deadline, cancelled)
            ready_cursor = None
            # Leave time for the protocol return and a final asset verification.
            remaining_ms = int((deadline - time.monotonic()) * 1000)
            reserve_ms = max(60, int(verify_ms * 1.5) + 100)
            if remaining_ms <= reserve_ms:
                raise EngineTimeout("No search time remains after observation verification")
            cursor = engine.mark()
            command = "position fen " + (getattr(position, 'base_fen', None) or START_FEN) + (" moves " + " ".join(position.history) if position.history else "")
            engine.send(command)
            engine.send(f"go movetime {remaining_ms - reserve_ms}")
            searching = True
            line, window = engine.wait(cursor, lambda item: item.startswith("bestmove "), deadline, cancelled)
            searching = False
            parts = line.split()
            if len(parts) < 2 or parts[1] not in legal:
                raise EngineAdapterError("Candidate returned no move or an illegal move: " + line)
            errors = [item for item in window if "command failed:" in item]
            if errors:
                raise EngineAdapterError(errors[0])
            self.spec.fingerprint()
            _check(deadline, cancelled)
            info = last_full_info(window)
            if multipv is not None:
                ranked = {}
                for item in window:
                    if not item.startswith('info ') or ' pv ' not in item or ' score ' not in item:
                        continue
                    fields = item.split()
                    try:
                        index = int(fields[fields.index('multipv') + 1]) if 'multipv' in fields else 1
                        move = fields[fields.index('pv') + 1]
                    except (ValueError, IndexError):
                        continue
                    if 1 <= index <= multipv and move in legal:
                        ranked[index] = move
                ordered = [ranked[i] for i in sorted(ranked)]
                info['ranked_moves'] = list(dict.fromkeys([parts[1], *ordered]))[:multipv]
                previous = next((value for name, value in self.spec.options.items()
                                 if name.casefold() == 'multipv'), '1')
                engine.send(_option_command('MultiPV', previous, self._options))
            info.update({"budget_ms": budget, "candidate_fingerprint": self.frozen_fingerprint["fingerprint"],
                         "legal_moves": list(legal)})
            return MoveSuggestion(move=parts[1], position_hash=position.position_hash,
                                  candidate_id=self.spec.id,
                                  elapsed_ms=(time.monotonic() - started) * 1000, info=info)
        except EngineCancelled:
            # Only background adapters opt into retaining a process. Consume the
            # old bestmove before any new position/search can use this stream.
            engine = self._engine
            retained = False
            if self._reuse_on_cancel and reusable and engine is not None and not self._shutdown.is_set():
                try:
                    drain_deadline = time.monotonic() + .25
                    if searching:
                        engine.send('stop')
                        engine.wait(cursor, lambda line: line.startswith('bestmove '),
                                    drain_deadline, self._shutdown.is_set)
                    elif ready_cursor is not None:
                        engine.wait(ready_cursor, lambda line: line == 'readyok',
                                    drain_deadline, self._shutdown.is_set)
                    if multipv is not None:
                        previous = next((value for name, value in self.spec.options.items()
                                         if name.casefold() == 'multipv'), '1')
                        engine.send(_option_command('MultiPV', previous, self._options))
                    ready = engine.mark()
                    engine.send('isready')
                    engine.wait(ready, lambda line: line == 'readyok', drain_deadline, self._shutdown.is_set)
                    retained = True
                except EngineAdapterError:
                    pass
            if not retained:
                engine, self._engine = self._engine, None
                if engine is not None:
                    engine.close()
            raise
        except BaseException:
            engine, self._engine = self._engine, None
            if engine is not None:
                engine.close()
            raise
        finally:
            self._lock.release()
