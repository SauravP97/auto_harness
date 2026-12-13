from abc import ABC, abstractmethod
from gemma_client import GemmaClient
from data_classes import TaskTrace, DataSetRow


class AgenticHarness(ABC):

    @abstractmethod
    def solve(self, client: GemmaClient, row: DataSetRow) -> TaskTrace:
        pass
