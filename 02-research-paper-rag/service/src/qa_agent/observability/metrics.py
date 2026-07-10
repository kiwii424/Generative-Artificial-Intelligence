"""Minimal in-process metrics, rendered in Prometheus text exposition format.

Kept dependency-free on purpose: Cloud Run scales to zero and a single
process serves each instance, so process-local counters are sufficient
for the demo-scale service.
"""

import threading
from collections import defaultdict
from typing import Dict, List

_lock = threading.Lock()
_request_count: Dict[str, int] = defaultdict(int)  # status -> count
_request_latency_sum: float = 0.0
_request_latency_count: int = 0
_stage_latency_sum: Dict[str, float] = defaultdict(float)  # stage -> seconds
_stage_latency_count: Dict[str, int] = defaultdict(int)


def observe_request(status: str, latency_sec: float, stages: Dict[str, float]) -> None:
    global _request_latency_sum, _request_latency_count
    with _lock:
        _request_count[status] += 1
        _request_latency_sum += latency_sec
        _request_latency_count += 1
        for stage, sec in stages.items():
            _stage_latency_sum[stage] += sec
            _stage_latency_count[stage] += 1


def render_metrics() -> str:
    lines: List[str] = []
    with _lock:
        lines.append("# HELP qa_requests_total Total number of query requests")
        lines.append("# TYPE qa_requests_total counter")
        for status, count in sorted(_request_count.items()):
            lines.append(f'qa_requests_total{{status="{status}"}} {count}')

        lines.append("# HELP qa_request_latency_seconds End-to-end latency of /query in seconds")
        lines.append("# TYPE qa_request_latency_seconds summary")
        lines.append(f"qa_request_latency_seconds_sum {_request_latency_sum:.6f}")
        lines.append(f"qa_request_latency_seconds_count {_request_latency_count}")

        lines.append("# HELP qa_stage_latency_seconds Latency per pipeline stage")
        lines.append("# TYPE qa_stage_latency_seconds summary")
        for stage in sorted(_stage_latency_sum):
            lines.append(
                f'qa_stage_latency_seconds_sum{{stage="{stage}"}} {_stage_latency_sum[stage]:.6f}'
            )
            lines.append(
                f'qa_stage_latency_seconds_count{{stage="{stage}"}} {_stage_latency_count[stage]}'
            )
    return "\n".join(lines) + "\n"
