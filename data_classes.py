# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

from dataclasses import dataclass, field


@dataclass
class TokenUsage:
    prompt_tokens: int = 0
    output_tokens: int = 0
    api_calls: int = 0

    def add(self, prompt_t: int, output_t: int) -> None:
        self.prompt_tokens += prompt_t
        self.output_tokens += output_t
        self.api_calls += 1

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.output_tokens


@dataclass
class ExecResult:
    ok: bool
    passed_tests: int = 0
    total_tests: int = 0
    error_type: str = ""
    traceback_excerpt: str = ""


@dataclass
class TaskTrace:
    task_id: str
    model: str
    harness_name: str = ""
    usage: TokenUsage = field(default_factory=TokenUsage)
    latency_sec: float = 0.0
    turns_used: int = 0
    final_smoke_ok: bool = False
    error_history: list[str] = field(default_factory=list)
    final_solution: str = ""


@dataclass
class DataSetRow:
    task_id: str
    instruction_prompt: str
    libs: str
    test: str


@dataclass
class HarnessScoreRecord:
    class_name: str
    target_model: str
    goals: list[str]
    passed: int
    total: int
    score: float
    avg_api_calls: float
    avg_output_tokens: float
    avg_latency_sec: float
    failed_tasks: list[dict[str, str]] = field(default_factory=list)
    timestamp_utc: str = ""
    dev_score: float = 0.0
    validation_score: float = 0.0
