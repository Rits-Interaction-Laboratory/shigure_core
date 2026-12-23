"""Event models and ROS message → JSON mapping."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel, Field

from shigure_core.util.face_models_dir import (
    ConfirmationKind,
    RegistrationPhase,
    is_auto_numbered_user_id,
    is_pending_new_user_id,
)
from shigure_core.util.rank_order_merge_pending_store import (
    current_ros_domain_id,
)

# 入室時刻は日本時間（秒精度、+09:00）で返す。
JST = timezone(timedelta(hours=9))

UserEventType = Literal[
    'user_registered',
    'user_confirmed',
    'user_recognized',
    'registration_failed',
]


class UserEvent(BaseModel):
    type: UserEventType
    user_id: str
    people_id: Optional[str] = None
    score: Optional[float] = None
    message: str
    timestamp: str = Field(default_factory=lambda: _now_iso())
    # 連番 user のみ。初回骨格での新規登録確定 vs 別骨格での再確定。
    registration_phase: Optional[RegistrationPhase] = None
    # new_numbered=初回連番登録 / existing_numbered=既存連番 / named_existing=名前付き既存。
    confirmation_kind: Optional[ConfirmationKind] = None


class UserSummary(BaseModel):
    user_id: str
    feature_count: int
    profile_feature_count: int = 0


class UserEntered(BaseModel):
    """ユーザー確定（新規登録を含む）時に送る入室通知.

    user_id は辞書名（例: user_青葉 / user_new16）。
    display_name は user_ を除いた表示名（例: 青葉 / new16）。
    """

    user_id: str
    display_name: str
    entered_at: str
    registration_phase: Optional[RegistrationPhase] = None
    confirmation_kind: Optional[ConfirmationKind] = None


class ContactCandidate(BaseModel):
    """接触イベント1件。object_search_system が時刻+bboxで突き合わせる候補。

    bbox は [x, y, width, height]（左上原点、shigure のカメラ解像度基準）。
    bbox 列は migration 9/10 以降にのみ入るため、それ以前の行では None になる。
    """

    shigure_event_id: str
    action: str
    created_at: str
    person_id: Optional[str] = None
    face_name: Optional[str] = None
    object_id: Optional[str] = None
    people_bbox: Optional[list[float]] = None
    object_bbox: Optional[list[float]] = None


def _bbox_or_none(x, y, w, h) -> Optional[list[float]]:
    """4値が揃っている場合のみ [x, y, w, h] を返す。1つでも NULL なら None。"""
    if x is None or y is None or w is None or h is None:
        return None
    return [float(x), float(y), float(w), float(h)]


def contact_row_to_model(row: Dict[str, Any]) -> ContactCandidate:
    """EventRepository.select_contacts の1行を API レスポンスに変換する。"""
    created_at = row.get('created_at')
    return ContactCandidate(
        shigure_event_id=str(row.get('shigure_event_id')),
        action=str(row.get('action')),
        created_at=created_at.isoformat() if created_at is not None else '',
        person_id=row.get('person_id'),
        face_name=row.get('face_name'),
        object_id=row.get('object_id'),
        people_bbox=_bbox_or_none(
            row.get('people_bbox_x'), row.get('people_bbox_y'),
            row.get('people_bbox_width'), row.get('people_bbox_height'),
        ),
        object_bbox=_bbox_or_none(
            row.get('object_bbox_x'), row.get('object_bbox_y'),
            row.get('object_bbox_width'), row.get('object_bbox_height'),
        ),
    )


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def now_jst_iso() -> str:
    """現在時刻を日本時間の ISO8601（秒精度）で返す."""
    return datetime.now(JST).isoformat(timespec='seconds')


def ros_stamp_to_jst_iso(sec: int, nanosec: int) -> str:
    """ROS 時刻を日本時間の ISO8601（秒精度）へ変換する."""
    if sec <= 0 and nanosec <= 0:
        return now_jst_iso()
    moment = datetime.fromtimestamp(sec + nanosec / 1_000_000_000, tz=JST)
    return moment.isoformat(timespec='seconds')


def display_name_from_user_id(user_id: str) -> str:
    """辞書の user_id から表示名を返す（user_ 接頭辞は除く）."""
    prefix = 'user_'
    if user_id.startswith(prefix) and len(user_id) > len(prefix):
        return user_id[len(prefix):]
    return user_id


def rank_order_merge_proposal_to_dict(msg) -> Dict[str, Any]:
    """RankOrderMergeProposal をフロント向け JSON に変換する."""
    return {
        'type': 'rank_order_merge_proposal',
        'request_id': str(msg.request_id),
        'trigger_user': str(msg.trigger_user),
        'source_user': str(msg.source_user),
        'target_user': str(msg.target_user),
        'source_display_name': display_name_from_user_id(str(msg.source_user)),
        'target_display_name': display_name_from_user_id(str(msg.target_user)),
        'timestamp': ros_stamp_to_jst_iso(
            int(msg.header.stamp.sec),
            int(msg.header.stamp.nanosec),
        ),
        # 同一提案が複数ドメインの API から届くため、配信元ドメインを載せる。
        'ros_domain_id': current_ros_domain_id(),
    }


def entry_from_dictionary_update(
    people_id: str,
    name: str,
    entered_at: str,
    registration_phase: Optional[RegistrationPhase] = None,
    confirmation_kind: Optional[ConfirmationKind] = None,
) -> Optional[UserEntered]:
    """確定または新規登録のときだけ入室通知を作る.

    登録失敗（name が空または none）のときは None。
    """
    event = event_from_dictionary_update(
        people_id,
        name,
        registration_phase=registration_phase,
        confirmation_kind=confirmation_kind,
    )
    if event is None or event.type not in ('user_registered', 'user_confirmed'):
        return None
    return UserEntered(
        user_id=event.user_id,
        display_name=display_name_from_user_id(event.user_id),
        entered_at=entered_at,
        registration_phase=event.registration_phase,
        confirmation_kind=event.confirmation_kind,
    )


def event_from_dictionary_update(
    people_id: str,
    name: str,
    *,
    registration_phase: Optional[RegistrationPhase] = None,
    confirmation_kind: Optional[ConfirmationKind] = None,
) -> Optional[UserEvent]:
    if not name or name == 'none':
        return UserEvent(
            type='registration_failed',
            user_id='none',
            people_id=people_id,
            message=f'ユーザー登録に失敗しました（people_id={people_id}）',
        )
    extra = {
        'registration_phase': registration_phase,
        'confirmation_kind': confirmation_kind,
    }
    if confirmation_kind == 'new_numbered':
        return UserEvent(
            type='user_registered',
            user_id=name,
            people_id=people_id,
            message=f'新規ユーザー {name} が登録されました',
            **extra,
        )
    if confirmation_kind == 'existing_numbered':
        return UserEvent(
            type='user_confirmed',
            user_id=name,
            people_id=people_id,
            message=f'既存連番ユーザー {name} として確定しました',
            **extra,
        )
    if confirmation_kind == 'named_existing':
        return UserEvent(
            type='user_confirmed',
            user_id=name,
            people_id=people_id,
            message=f'既存ユーザー {name} として認識・確定しました',
            **extra,
        )
    # 後方互換（confirmation_kind 未指定）
    if is_pending_new_user_id(name) or is_auto_numbered_user_id(name):
        return UserEvent(
            type='user_registered',
            user_id=name,
            people_id=people_id,
            message=f'新規ユーザー {name} が登録されました',
            **extra,
        )
    if name.startswith('user'):
        return UserEvent(
            type='user_confirmed',
            user_id=name,
            people_id=people_id,
            message=f'既存ユーザー {name} として認識・確定しました',
            **extra,
        )
    return UserEvent(
        type='user_confirmed',
        user_id=name,
        people_id=people_id,
        message=f'ユーザー {name} が確定しました',
        **extra,
    )


def event_from_face_recognition(face_id: str, score: float) -> Optional[UserEvent]:
    if face_id.endswith('@profile'):
        base_id = face_id.replace('@profile', '')
        if base_id == 'unknown':
            return None
        return UserEvent(
            type='user_recognized',
            user_id=base_id,
            score=score,
            message=f'横顔で {base_id} を認識しました（score={score:.2f}）',
        )
    if face_id == 'unknown' or not face_id.startswith('user'):
        return None
    return UserEvent(
        type='user_recognized',
        user_id=face_id,
        score=score,
        message=f'{face_id} を認識しました（score={score:.2f}）',
    )


def user_event_to_dict(event: UserEvent) -> Dict[str, Any]:
    return event.model_dump()


def recognition_scores_to_dict(msg) -> Dict[str, Any]:
    """RecognitionHistory を people_id ごとの候補累積スコアへ変換する。

    出力の scores は「今映っている各 people_id → 候補face_id → その累積スコア」の
    入れ子マップになる（例: {"1": {"user_new1": 10.0, "user_new2": 1.0}}）。
    accumulate_score は people_tracking 側で認識のたびに加算された累積値。
    """
    scores: Dict[str, Dict[str, float]] = {}
    for user in msg.users:
        candidates: Dict[str, float] = {}
        for rec in user.face_info:
            if not rec.id or rec.id == 'none':
                continue
            candidates[rec.id] = round(float(rec.accumulate_score), 4)
        scores[user.people_id] = candidates
    return {
        'type': 'cumulative_scores',
        'scores': scores,
        'timestamp': _now_iso(),
    }
