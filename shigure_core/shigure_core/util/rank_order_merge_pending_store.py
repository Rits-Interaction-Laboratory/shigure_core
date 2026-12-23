"""rank-order マージの承認待ち提案を face_models 配下の JSON で永続化する."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

JST = timezone(timedelta(hours=9))
PENDING_MERGE_FILENAME = 'rank_order_merge_pending.json'


def current_ros_domain_id() -> int:
    """実行中プロセスの ROS_DOMAIN_ID を返す。未設定・不正値は ROS 2 既定の 0."""
    raw = os.environ.get('ROS_DOMAIN_ID', '0')
    try:
        return int(raw)
    except (TypeError, ValueError):
        return 0


def pending_merge_store_path(face_models_dir: Path | str) -> Path:
    return Path(face_models_dir) / PENDING_MERGE_FILENAME


def _now_jst_iso() -> str:
    return datetime.now(JST).isoformat(timespec='seconds')


def load_pending_proposals(
    face_models_dir: Path | str,
) -> List[Dict[str, Any]]:
    """ディスクから承認待ち提案一覧を読む（無ければ空）."""
    path = pending_merge_store_path(face_models_dir)
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding='utf-8'))
    except (json.JSONDecodeError, OSError):
        return []
    proposals = raw.get('proposals')
    if not isinstance(proposals, list):
        return []
    out: List[Dict[str, Any]] = []
    for item in proposals:
        if not isinstance(item, dict):
            continue
        request_id = str(item.get('request_id', '')).strip()
        source_user = str(item.get('source_user', '')).strip()
        target_user = str(item.get('target_user', '')).strip()
        if not request_id or not source_user or not target_user:
            continue
        out.append({
            'request_id': request_id,
            'trigger_user': str(item.get('trigger_user', '')).strip()
            or source_user,
            'source_user': source_user,
            'target_user': target_user,
            'people_id': str(item.get('people_id', '')).strip(),
            'timestamp': str(item.get('timestamp') or _now_jst_iso()),
        })
    return out


def save_pending_proposals(
    face_models_dir: Path | str,
    proposals: List[Dict[str, Any]],
) -> None:
    """承認待ち提案を face_models 配下へ原子書き込みする."""
    base = Path(face_models_dir)
    base.mkdir(parents=True, exist_ok=True)
    path = pending_merge_store_path(base)
    payload = {
        'version': 1,
        'proposals': proposals,
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2) + '\n'
    fd, tmp_name = tempfile.mkstemp(
        dir=str(base),
        prefix='.rank_order_merge_pending_',
        suffix='.tmp',
    )
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as fh:
            fh.write(text)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def clear_pending_proposals(face_models_dir: Path | str) -> None:
    """承認待ちファイルを空にする."""
    save_pending_proposals(face_models_dir, [])


def _display_name_from_user_id(user_id: str) -> str:
    prefix = 'user_'
    if user_id.startswith(prefix) and len(user_id) > len(prefix):
        return user_id[len(prefix):]
    return user_id


def proposal_to_api_payload(record: Dict[str, Any]) -> Dict[str, Any]:
    """フロント / WebSocket 向け JSON に変換する."""
    source = str(record['source_user'])
    target = str(record['target_user'])
    return {
        'type': 'rank_order_merge_proposal',
        'request_id': str(record['request_id']),
        'trigger_user': str(record.get('trigger_user') or source),
        'source_user': source,
        'target_user': target,
        'source_display_name': _display_name_from_user_id(source),
        'target_display_name': _display_name_from_user_id(target),
        'timestamp': str(record.get('timestamp') or _now_jst_iso()),
        # 同一提案が複数ドメインの API から届くため、配信元ドメインを載せる。
        'ros_domain_id': current_ros_domain_id(),
    }


def pending_dataclass_to_record(
    *,
    request_id: str,
    trigger_user: str,
    source_user: str,
    target_user: str,
    people_id: str,
    timestamp: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        'request_id': request_id,
        'trigger_user': trigger_user or source_user,
        'source_user': source_user,
        'target_user': target_user,
        'people_id': people_id or '',
        'timestamp': timestamp or _now_jst_iso(),
    }
