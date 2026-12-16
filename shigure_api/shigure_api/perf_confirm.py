"""確定付近の WS / PCA 遅延調査用ログ（SHIGURE_PERF_CONFIRM=1）."""

from __future__ import annotations

import json
import os
import time
from typing import Any

ENABLED = os.environ.get('SHIGURE_PERF_CONFIRM', '').lower() in ('1', 'true', 'yes')
LOG_PATH = os.environ.get('SHIGURE_PERF_CONFIRM_LOG', '/tmp/shigure_confirm_perf.jsonl')


def perf_log(kind: str, **fields: Any) -> None:
    if not ENABLED:
        return
    record = {'kind': kind, 't_mono': time.monotonic(), **fields}
    try:
        with open(LOG_PATH, 'a', encoding='utf-8') as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + '\n')
    except OSError:
        pass
