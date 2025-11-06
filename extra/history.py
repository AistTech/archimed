
from abc import ABC, abstractmethod


class History(ABC):
    @abstractmethod
    def add_entry(self, entry, **kwargs): ...

    @abstractmethod
    def get_entries(self, n: int = 1, **kwargs) -> list[dict]: ...

    @abstractmethod
    def remove_entry(self, index: int, **kwargs): ...

    @abstractmethod
    def clear(self, **kwargs): ...

    @abstractmethod
    def is_enabled(self, **kwargs) -> bool: return False

    @abstractmethod
    def copy(self, **kwargs) -> 'History': ...

class InMemory(History):
    def __init__(self, entries: list[dict] = None, enabled: bool = True, max_size: int = 10000):
        self.entries = entries if entries else []
        self.enabled = enabled
        self.max_size = max_size

    def add_entry(self, entry, **kwargs):
        if not self.enabled or len(self.entries) >= self.max_size: return entry
        self.entries.append(entry)

    def get_entries(self, n: int = 1, **kwargs) -> list[dict]: return self.entries[-n:]
    def remove_entry(self, index: int, **kwargs):
        if 0 <= index < len(self.entries): del self.entries[index]
    def clear(self, **kwargs): self.entries = []; self.enabled = True; self.max_size = 10000
    def is_enabled(self, **kwargs) -> bool: return self.enabled
    def copy(self, **kwargs) -> 'History': return InMemory(entries=self.entries.copy(), enabled=self.enabled, max_size=self.max_size)
