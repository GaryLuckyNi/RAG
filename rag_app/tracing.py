import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path


TRACE_PATH = Path("logs/rag_traces.jsonl")


@dataclass(frozen=True)
class TraceEvent:
    kind: str
    question: str
    sources: list[str]
    metadata: dict[str, object]


def write_trace(event: TraceEvent, path: Path = TRACE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(event)
    payload["timestamp"] = datetime.now(timezone.utc).isoformat()
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(payload, ensure_ascii=False) + "\n")
