from contextlib import contextmanager
from time import perf_counter


class StageTimer:
    """Collects wall-clock milliseconds per pipeline stage."""

    def __init__(self):
        self.stages = {}

    @contextmanager
    def stage(self, name):
        start = perf_counter()
        try:
            yield
        finally:
            self.add(name, (perf_counter() - start) * 1000)

    def add(self, name, milliseconds):
        self.stages[name] = self.stages.get(name, 0.0) + milliseconds

    def get(self, name):
        return self.stages.get(name)

    def rounded(self):
        return {name: round(value, 2) for name, value in self.stages.items()}
