"""Mały bufor stanu współdzielony między procesem eksperymentu a próbnikiem.

Proces eksperymentu zapisuje tu *co aktualnie się wykonuje* (id linii kodu,
id etapu, faza pomiaru), a próbnik zasobów odczytuje te wartości w chwili
pobierania próbki. Dzięki temu przypisanie zużycia RAM/CPU/GPU do fragmentu
kodu działa także wtedy, gdy próbnik jest osobnym procesem (brak blokady GIL).
"""
from __future__ import annotations

SLOT_LOC = 0      # id aktualnie wykonywanej linii (0 = brak / poza kodem)
SLOT_STAGE = 1    # id aktualnego jawnego etapu (0 = brak)
SLOT_PHASE = 2    # faza pomiaru (PHASE_*)
SLOT_STOP = 3     # 1 = próbnik ma zakończyć pracę
SLOT_READY = 4    # 1 = próbnik gotowy (ustawia próbnik)
SLOT_SAMPLES = 5  # licznik próbek (ustawia próbnik)
N_SLOTS = 8

PHASE_BASELINE = 0
PHASE_RUN = 1
PHASE_END = 2


class StateBuffer:
    """Tablica int64 — lokalna (wątek) albo w pamięci współdzielonej (proces)."""

    def __init__(self, view, shm=None, owner=False):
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
        try:  # POSIX: nie pozwól resource_trackerowi usunąć segmentu właściciela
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
