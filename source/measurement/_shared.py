"""Bufor stanu współdzielony między procesem eksperymentu a próbnikiem."""
from __future__ import annotations

SLOT_LOC = 0      # id bieżącej linii kodu (0 = poza śledzonym kodem)
SLOT_STAGE = 1    # id aktywnego etapu stage() (0 = brak)
SLOT_PHASE = 2    # faza pomiaru (PHASE_*)
SLOT_STOP = 3     # 1 = sygnał zatrzymania próbnika
SLOT_READY = 4    # 1 = próbnik zainicjalizowany
SLOT_SAMPLES = 5  # licznik zebranych próbek
N_SLOTS = 8

PHASE_BASELINE = 0
PHASE_RUN = 1
PHASE_END = 2


class StateBuffer:
    """Tablica 8 x int64 w pamięci lokalnej (wątek) lub współdzielonej (proces)."""

    def __init__(self, view, shm=None, owner: bool = False):
        self.view = view
        self._shm = shm
        self._owner = owner

    @classmethod
    def create_local(cls) -> "StateBuffer":
        return cls(memoryview(bytearray(8 * N_SLOTS)).cast("q"))

    @classmethod
    def create_shared(cls) -> "StateBuffer":
        from multiprocessing import shared_memory

        shm = shared_memory.SharedMemory(create=True, size=8 * N_SLOTS)
        view = shm.buf.cast("q")
        for i in range(N_SLOTS):
            view[i] = 0
        return cls(view, shm, owner=True)

    @classmethod
    def attach(cls, name: str) -> "StateBuffer":
        from multiprocessing import shared_memory

        shm = shared_memory.SharedMemory(name=name)
        try:
            from multiprocessing import resource_tracker

            resource_tracker.unregister(shm._name, "shared_memory")  # type: ignore[attr-defined]
        except Exception:
            pass
        return cls(shm.buf.cast("q"), shm, owner=False)

    @property
    def name(self) -> str | None:
        return self._shm.name if self._shm is not None else None

    def __getitem__(self, i: int) -> int:
        return self.view[i]

    def __setitem__(self, i: int, value: int) -> None:
        self.view[i] = value

    def close(self) -> None:
        try:
            self.view.release()
        except Exception:
            pass
        if self._shm is not None:
            try:
                self._shm.close()
                if self._owner:
                    self._shm.unlink()
            except Exception:
                pass
            self._shm = None
