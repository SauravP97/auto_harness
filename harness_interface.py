from abc import ABC, abstractmethod
from gemma_client import GemmaClient
from data_classes import TaskTrace


class AgenticHarness(ABC):

    @abstractmethod
    def solve(self, client: GemmaClient) -> TaskTrace:
        pass