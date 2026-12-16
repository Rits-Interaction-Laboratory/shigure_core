"""FastAPI application: WebSocket events + REST user list."""

from __future__ import annotations

import asyncio
import logging
import queue
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import AsyncIterator, List, Optional, Set

from fastapi import FastAPI, Header, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from shigure_api.config import (
    API_KEY,
    FACE_MODELS_DIR,
    IPHONE_IMAGE_TOPIC,
    IPHONE_MODE,
    PCA_REDRAW_EVERY,
    PCA_SHOW_FULL_DICTIONARY,
    PCA_TRAJECTORY_MAX_POINTS,
    default_pca_model_path,
)
from shigure_api.iphone_image_ingress import (
    iphone_image_ingress_ready,
    publish_iphone_jpeg_from_api,
)
from shigure_api.events import (
    ContactCandidate,
    UserEntered,
    UserEvent,
    UserSummary,
    contact_row_to_model,
    display_name_from_user_id,
    user_event_to_dict,
)

from shigure_api.feature_images import find_face_image_path, load_face_thumbnail
from shigure_api.pca_plot import PcaPlotHub, PcaPlotStateBuilder, state_to_dict
from shigure_api.tracking_debug import TrackingDebugHub
from shigure_core.util.rank_order_merge_pending_store import (
    clear_pending_proposals,
    load_pending_proposals,
    proposal_to_api_payload,
)

logger = logging.getLogger(__name__)


class EventHub:
    """Broadcast UserEvent to all connected WebSocket clients."""

    def __init__(self) -> None:
        self._clients: Set[WebSocket] = set()
        self._lock = asyncio.Lock()
        self._thread_queue: queue.Queue[object] = queue.Queue()
        self._history: List[UserEvent] = []
        self._history_limit = 100
        # 直近の累積スコア配信（cumulative_scores）。新規接続時のスナップショット用。
        self._latest_recognition_scores: Optional[dict] = None
        self._loop: asyncio.AbstractEventLoop | None = None

    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        asyncio.create_task(self._broadcast_loop())

    def enqueue(self, event: UserEvent) -> None:
        """Thread-safe enqueue from ROS callback thread."""
        self._thread_queue.put_nowait(event)

    def enqueue_recognition_scores(self, payload: dict) -> None:
        """Thread-safe: RecognitionHistory 由来の累積スコア配信を投入する（ROSスレッドから）。"""
        self._thread_queue.put_nowait(payload)

    async def handle_event(self, event: UserEvent) -> List[dict]:
        self._history.append(event)
        if len(self._history) > self._history_limit:
            self._history = self._history[-self._history_limit:]
        return [user_event_to_dict(event)]

    async def broadcast(self, payloads: List[dict]) -> None:
        async with self._lock:
            dead: List[WebSocket] = []
            for ws in self._clients:
                try:
                    for payload in payloads:
                        await ws.send_json(payload)
                except Exception:
                    dead.append(ws)
            for ws in dead:
                self._clients.discard(ws)

    async def _broadcast_loop(self) -> None:
        while True:
            item = await asyncio.to_thread(self._thread_queue.get)
            if isinstance(item, dict):
                # ROS由来の完成済みペイロード（cumulative_scores 等）はそのまま配信する。
                if item.get('type') == 'cumulative_scores':
                    self._latest_recognition_scores = item
                payloads = [item]
            else:
                payloads = await self.handle_event(item)
            if payloads:
                await self.broadcast(payloads)

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self._lock:
            self._clients.add(websocket)
        for item in self.recent_events(limit=20):
            await websocket.send_json(item)
        if self._latest_recognition_scores is not None:
            await websocket.send_json(self._latest_recognition_scores)

    async def disconnect(self, websocket: WebSocket) -> None:
        async with self._lock:
            self._clients.discard(websocket)

    def recent_events(self, limit: int = 50) -> List[dict]:
        return [user_event_to_dict(e) for e in self._history[-limit:]]


class EntryHub:
    """確定・新規登録の入室通知を WebSocket クライアントへ送る."""

    def __init__(self) -> None:
        self._clients: Set[WebSocket] = set()
        self._lock = asyncio.Lock()
        self._thread_queue: queue.Queue[UserEntered] = queue.Queue()
        self._history: List[UserEntered] = []
        self._history_limit = 100

    async def start(self) -> None:
        asyncio.create_task(self._broadcast_loop())

    def enqueue(self, entry: UserEntered) -> None:
        """ROS コールバックスレッドから入室通知を投入する."""
        self._thread_queue.put_nowait(entry)

    async def broadcast(self, payloads: List[dict]) -> None:
        async with self._lock:
            dead: List[WebSocket] = []
            for ws in self._clients:
                try:
                    for payload in payloads:
                        await ws.send_json(payload)
                except Exception:
                    dead.append(ws)
            for ws in dead:
                self._clients.discard(ws)

    async def _broadcast_loop(self) -> None:
        while True:
            entry = await asyncio.to_thread(self._thread_queue.get)
            self._history.append(entry)
            if len(self._history) > self._history_limit:
                self._history = self._history[-self._history_limit:]
            await self.broadcast([entry.model_dump()])

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self._lock:
            self._clients.add(websocket)
        for item in self.recent_entries(limit=20):
            await websocket.send_json(item)

    async def disconnect(self, websocket: WebSocket) -> None:
        async with self._lock:
            self._clients.discard(websocket)

    def recent_entries(self, limit: int = 50) -> List[dict]:
        return [entry.model_dump() for entry in self._history[-limit:]]


class UserNamesHub:
    """入室通知と同じタイミングで、全ユーザー名を WebSocket へ送る."""

    def __init__(self) -> None:
        self._clients: Set[WebSocket] = set()
        self._lock = asyncio.Lock()
        self._thread_queue: queue.Queue[dict] = queue.Queue()
        self._latest: Optional[dict] = None

    async def start(self) -> None:
        asyncio.create_task(self._broadcast_loop())

    def enqueue(self, payload: dict) -> None:
        """ROS コールバックスレッドから全ユーザー名を投入する."""
        self._thread_queue.put_nowait(payload)

    async def broadcast(self, payload: dict) -> None:
        async with self._lock:
            dead: List[WebSocket] = []
            for ws in self._clients:
                try:
                    await ws.send_json(payload)
                except Exception:
                    dead.append(ws)
            for ws in dead:
                self._clients.discard(ws)

    async def _broadcast_loop(self) -> None:
        while True:
            payload = await asyncio.to_thread(self._thread_queue.get)
            self._latest = payload
            await self.broadcast(payload)

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self._lock:
            self._clients.add(websocket)
            latest = self._latest
        if latest is not None:
            await websocket.send_json(latest)

    async def disconnect(self, websocket: WebSocket) -> None:
        async with self._lock:
            self._clients.discard(websocket)


class RankOrderMergeDecisionBody(BaseModel):
    """rank-order マージ提案への応答."""

    request_id: str = Field(..., min_length=1)
    approve: bool


class RankOrderMergeProposalHub:
    """rank-order マージ提案を WebSocket で配信する."""

    def __init__(self) -> None:
        self._clients: Set[WebSocket] = set()
        self._lock = asyncio.Lock()
        self._thread_queue: queue.Queue[dict] = queue.Queue()
        self._pending: List[dict] = []
        self._pending_limit = 50
        self._loop: asyncio.AbstractEventLoop | None = None

    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        asyncio.create_task(self._broadcast_loop())

    def enqueue(self, payload: dict) -> None:
        self._thread_queue.put_nowait(payload)

    async def _broadcast_loop(self) -> None:
        while True:
            payload = await asyncio.to_thread(self._thread_queue.get)
            rid = str(payload.get('request_id', '')).strip()
            if rid:
                self._pending = [
                    p for p in self._pending
                    if str(p.get('request_id', '')).strip() != rid
                ]
            self._pending.append(payload)
            if len(self._pending) > self._pending_limit:
                self._pending = self._pending[-self._pending_limit:]
            await self.broadcast([payload])

    async def broadcast(self, payloads: List[dict]) -> None:
        async with self._lock:
            dead: List[WebSocket] = []
            for ws in self._clients:
                try:
                    for payload in payloads:
                        await ws.send_json(payload)
                except Exception:
                    dead.append(ws)
            for ws in dead:
                self._clients.discard(ws)

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self._lock:
            self._clients.add(websocket)
            snapshot = list(self._pending)
        for item in snapshot:
            await websocket.send_json(item)

    async def disconnect(self, websocket: WebSocket) -> None:
        async with self._lock:
            self._clients.discard(websocket)

    def pending_proposals(self) -> List[dict]:
        seen: set[str] = set()
        out: List[dict] = []
        for item in self._pending:
            rid = str(item.get('request_id', ''))
            if not rid or rid in seen:
                continue
            seen.add(rid)
            out.append(item)
        return out

    def remove_proposal(self, request_id: str) -> None:
        self._pending = [
            p for p in self._pending if p.get('request_id') != request_id
        ]

    def clear_all_proposals(self) -> int:
        """承認待ちスナップショットをすべて削除する."""
        count = len(self._pending)
        self._pending.clear()
        return count

    def seed_from_disk(self, payloads: List[dict]) -> int:
        """起動時にディスク復元分を hub へ載せる（request_id で上書き）."""
        added = 0
        for payload in payloads:
            rid = str(payload.get('request_id', '')).strip()
            if not rid:
                continue
            self._pending = [
                p for p in self._pending
                if str(p.get('request_id', '')).strip() != rid
            ]
            self._pending.append(payload)
            added += 1
        if len(self._pending) > self._pending_limit:
            self._pending = self._pending[-self._pending_limit:]
        return added


hub = EventHub()
entry_hub = EntryHub()
user_names_hub = UserNamesHub()
rank_order_merge_hub = RankOrderMergeProposalHub()
pca_hub = PcaPlotHub()
tracking_debug_hub = TrackingDebugHub()
pca_builder: PcaPlotStateBuilder | None = None


def init_pca_builder(face_models_dir: Path | None = None) -> PcaPlotStateBuilder:
    global pca_builder
    base = face_models_dir or FACE_MODELS_DIR
    pca_builder = PcaPlotStateBuilder(
        base,
        default_pca_model_path(base),
        redraw_every=PCA_REDRAW_EVERY,
        trajectory_max_points=PCA_TRAJECTORY_MAX_POINTS,
        show_full_dictionary=PCA_SHOW_FULL_DICTIONARY,
    )
    return pca_builder


def _resolve_api_key(
    x_api_key: str | None = None,
    api_key: str | None = None,
) -> str | None:
    return x_api_key or api_key


def _verify_api_key(
    x_api_key: str | None = None,
    api_key: str | None = None,
) -> None:
    if not API_KEY:
        return
    if _resolve_api_key(x_api_key, api_key) != API_KEY:
        raise HTTPException(status_code=401, detail='Invalid API key')


def _scan_users(face_models_dir: Path) -> List[UserSummary]:
    if not face_models_dir.is_dir():
        return []
    users: List[UserSummary] = []
    for user_dir in sorted(face_models_dir.glob('user_*')):
        if not user_dir.is_dir():
            continue
        user_id = user_dir.name
        frontal = len(list(user_dir.glob('*.npy')))
        profile_dir = user_dir / 'profile'
        profile = len(list(profile_dir.glob('*.npy'))) if profile_dir.is_dir() else 0
        users.append(
            UserSummary(
                user_id=user_id,
                feature_count=frontal,
                profile_feature_count=profile,
            )
        )
    return users


def list_user_names(face_models_dir: Path, extra_user_id: str | None = None) -> dict:
    """顔辞書にある全ユーザーの名前だけを返す.

    各要素は user_id と display_name のみ。直前に確定したユーザーが
    まだディスクに無い場合は extra_user_id を加えて含める。
    """
    user_ids: List[str] = []
    if face_models_dir.is_dir():
        for user_dir in sorted(face_models_dir.glob('user_*')):
            if user_dir.is_dir():
                user_ids.append(user_dir.name)
    if extra_user_id and extra_user_id not in user_ids:
        user_ids.append(extra_user_id)
        user_ids.sort()
    return {
        'users': [
            {
                'user_id': user_id,
                'display_name': display_name_from_user_id(user_id),
            }
            for user_id in user_ids
        ],
    }


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    await hub.start()
    await entry_hub.start()
    await user_names_hub.start()
    restored = load_pending_proposals(FACE_MODELS_DIR)
    if restored:
        rank_order_merge_hub.seed_from_disk(
            [proposal_to_api_payload(row) for row in restored],
        )
    await rank_order_merge_hub.start()
    await pca_hub.start()
    await tracking_debug_hub.start()
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title='Shigure API',
        description='Face recognition events for iOS / React Native clients',
        version='0.1.0',
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=['*'],
        allow_credentials=True,
        allow_methods=['*'],
        allow_headers=['*'],
    )

    @app.get('/health')
    def health() -> dict:
        return {
            'status': 'ok',
            'face_models_dir': str(FACE_MODELS_DIR),
            'face_models_exists': FACE_MODELS_DIR.is_dir(),
            'iphone_image_topic': IPHONE_IMAGE_TOPIC,
            'iphone_mode': IPHONE_MODE,
            'iphone_image_ingress_ready': iphone_image_ingress_ready(),
            'pca_show_full_dictionary': (
                pca_builder.show_full_dictionary
                if pca_builder is not None
                else PCA_SHOW_FULL_DICTIONARY
            ),
        }

    @app.post('/api/iphone/frame')
    async def post_iphone_frame(
        request: Request,
        x_api_key: str | None = Header(default=None, alias='X-API-Key'),
        api_key: str | None = Query(default=None),
    ) -> dict:
        """iPhone からの JPEG 1 枚を受け取り ROS CompressedImage として配信する."""
        _verify_api_key(x_api_key, api_key)
        if not iphone_image_ingress_ready():
            raise HTTPException(
                status_code=503,
                detail='iPhone image ingress ROS node not ready',
            )
        body = await request.body()
        if not body:
            raise HTTPException(status_code=400, detail='Empty body')
        try:
            publish_iphone_jpeg_from_api(body)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {'ok': True, 'bytes': len(body), 'topic': IPHONE_IMAGE_TOPIC}

    @app.websocket('/ws/iphone/frame')
    async def ws_iphone_frame(websocket: WebSocket) -> None:
        """バイナリ JPEG フレームを連続受信し ROS へ配信する（image/jpeg バイト列）."""
        if API_KEY:
            key = websocket.query_params.get('api_key')
            if key != API_KEY:
                await websocket.close(code=4401, reason='Invalid API key')
                return
        await websocket.accept()
        if not iphone_image_ingress_ready():
            await websocket.close(
                code=1013,
                reason='iPhone image ingress ROS node not ready',
            )
            return
        try:
            while True:
                message = await websocket.receive()
                if message.get('type') == 'websocket.disconnect':
                    break
                data = message.get('bytes')
                if data:
                    try:
                        publish_iphone_jpeg_from_api(data)
                    except RuntimeError:
                        await websocket.close(
                            code=1013, reason='iPhone ingress publish failed'
                        )
                        break
                    continue
                text = message.get('text')
                if text:
                    await websocket.close(
                        code=1003, reason='Send binary JPEG frames only'
                    )
                    break
        except WebSocketDisconnect:
            pass

    @app.get('/pca/show_full_dictionary')
    def get_show_full_dictionary(
        x_api_key: str | None = Header(default=None, alias='X-API-Key'),
    ) -> dict:
        """辞書全特徴の API 配信モードの現在値を返す."""
        _verify_api_key(x_api_key)
        if pca_builder is None:
            raise HTTPException(status_code=503, detail='PCA builder not initialized')
        return {'show_full_dictionary': pca_builder.show_full_dictionary}

    @app.put('/pca/show_full_dictionary')
    def put_show_full_dictionary(
        enabled: bool = Query(..., description='true で辞書の全特徴を PCA API に含める'),
        x_api_key: str | None = Header(default=None, alias='X-API-Key'),
    ) -> dict:
        """辞書全特徴の API 配信モードを切り替えて、最新 state を再配信する."""
        _verify_api_key(x_api_key)
        if pca_builder is None:
            raise HTTPException(status_code=503, detail='PCA builder not initialized')
        pca_builder.set_show_full_dictionary(enabled)
        pca_hub.enqueue(state_to_dict(pca_builder.build_state()))
        return {'show_full_dictionary': pca_builder.show_full_dictionary}

    @app.get('/users', response_model=List[UserSummary])
    def list_users(x_api_key: str | None = Header(default=None, alias='X-API-Key')) -> List[UserSummary]:
        _verify_api_key(x_api_key)
        return _scan_users(FACE_MODELS_DIR)

    @app.get('/events/recent')
    def recent_events(
        limit: int = 50,
        x_api_key: str | None = Header(default=None, alias='X-API-Key'),
    ) -> dict:
        _verify_api_key(x_api_key)
        return {'events': hub.recent_events(limit=limit)}

    @app.get('/entries/recent')
    def recent_entries(
        limit: int = 50,
        x_api_key: str | None = Header(default=None, alias='X-API-Key'),
    ) -> dict:
        """ユーザー確定（新規登録を含む）の入室通知履歴を返す."""
        _verify_api_key(x_api_key)
        return {'entries': entry_hub.recent_entries(limit=limit)}

    @app.get('/user_names')
    def get_user_names(
        x_api_key: str | None = Header(default=None, alias='X-API-Key'),
    ) -> dict:
        """全ユーザーの名前（user_id と display_name）だけを返す."""
        _verify_api_key(x_api_key)
        return list_user_names(FACE_MODELS_DIR)

    @app.get('/api/rank_order_merge/proposals')
    def get_rank_order_merge_proposals(
        x_api_key: str | None = Header(default=None, alias='X-API-Key'),
    ) -> dict:
        """承認待ちの rank-order マージ提案一覧（再接続時のスナップショット用）。"""
        _verify_api_key(x_api_key)
        return {'proposals': rank_order_merge_hub.pending_proposals()}

    @app.post('/api/rank_order_merge/clear')
    def post_rank_order_merge_clear(
        x_api_key: str | None = Header(default=None, alias='X-API-Key'),
    ) -> dict:
        """承認待ちマージ提案をすべて破棄する（ROS 側の待ちキューも拒否で解放）。"""
        _verify_api_key(x_api_key)
        from shigure_api.ros_bridge import request_rank_order_merge_decision

        ids = {
            str(p.get('request_id', '')).strip()
            for p in rank_order_merge_hub.pending_proposals()
        }
        ids.discard('')
        rejected: List[str] = []
        for request_id in sorted(ids):
            success, _message = request_rank_order_merge_decision(
                request_id,
                False,
                timeout_sec=15.0,
            )
            if success:
                rejected.append(request_id)
        cleared = rank_order_merge_hub.clear_all_proposals()
        clear_pending_proposals(FACE_MODELS_DIR)
        return {
            'ok': True,
            'cleared_hub_entries': cleared,
            'ros_rejected': rejected,
            'ros_unknown_or_failed': sorted(ids - set(rejected)),
        }

    @app.post('/api/rank_order_merge/decision')
    def post_rank_order_merge_decision(
        body: RankOrderMergeDecisionBody,
        x_api_key: str | None = Header(default=None, alias='X-API-Key'),
    ) -> dict:
        """マージ提案を承認または拒否する（people_recognition へ転送）。"""
        _verify_api_key(x_api_key)
        from shigure_api.ros_bridge import request_rank_order_merge_decision

        action = 'approve' if body.approve else 'reject'
        logger.info(
            '[rank_order] POST /api/rank_order_merge/decision %s request_id=%s',
            action,
            body.request_id,
        )
        success, message = request_rank_order_merge_decision(
            body.request_id,
            body.approve,
        )
        if not success:
            logger.warning(
                '[rank_order] POST /api/rank_order_merge/decision failed: %s '
                'request_id=%s',
                message,
                body.request_id,
            )
            raise HTTPException(status_code=409, detail=message)
        rank_order_merge_hub.remove_proposal(body.request_id)
        logger.info(
            '[rank_order] POST /api/rank_order_merge/decision ok %s request_id=%s '
            'message=%r',
            action,
            body.request_id,
            message,
        )
        return {
            'ok': True,
            'request_id': body.request_id,
            'approve': body.approve,
            'message': message,
        }

    @app.get('/contacts', response_model=List[ContactCandidate])
    def list_contacts(
        date_from: datetime = Query(alias='from', description='時間窓の開始 (ISO8601)'),
        date_to: datetime = Query(alias='to', description='時間窓の終了 (ISO8601)'),
        action: str | None = Query(default=None, description='bring_in / take_out で絞り込む'),
        x_api_key: str | None = Header(default=None, alias='X-API-Key'),
    ) -> List[ContactCandidate]:
        """指定時間窓の接触イベントを人物名・2D bbox付きで返す。

        object_search_system が「時刻+bbox」で SAM2 物体に人物を帰属させるための照会口。
        IoU 判定は呼び出し側の責務なので、ここでは候補を絞らず時間窓で返すだけにする。
        """
        _verify_api_key(x_api_key)
        if date_from > date_to:
            raise HTTPException(status_code=400, detail='from must be earlier than to')
        try:
            # shigure_core / mysql-connector を import 時点で要求しないよう遅延 import する
            from shigure_core.db.event_repository import EventRepository

            rows = EventRepository.select_contacts(date_from, date_to, action)
        except Exception as exc:
            # DB 断でも API 全体は落とさない（顔認識イベント配信は継続させる）
            raise HTTPException(status_code=503, detail=f'DB query failed: {exc}') from exc
        return [contact_row_to_model(row) for row in rows]

    @app.get('/api/users/{user_id}/features/{feature_num}/face')
    def get_feature_face(
        user_id: str,
        feature_num: int,
        x_api_key: str | None = Header(default=None, alias='X-API-Key'),
        api_key: str | None = Query(default=None),
    ) -> Response:
        """Return a JPEG thumbnail for face_models/{user_id}/{user_id}_{feature_num}.jpg."""
        _verify_api_key(x_api_key, api_key)
        image_path = find_face_image_path(FACE_MODELS_DIR, user_id, feature_num)
        if image_path is None or not image_path.is_file():
            raise HTTPException(
                status_code=404,
                detail=f'Face image not found for user_id={user_id} feature_num={feature_num}',
            )
        try:
            body = load_face_thumbnail(image_path)
        except OSError as exc:
            raise HTTPException(status_code=404, detail=f'Face image unreadable: {exc}') from exc
        return Response(content=body, media_type='image/jpeg')

    @app.websocket('/ws/events')
    async def ws_events(websocket: WebSocket) -> None:
        if API_KEY:
            key = websocket.query_params.get('api_key')
            if key != API_KEY:
                await websocket.close(code=4401, reason='Invalid API key')
                return
        await hub.connect(websocket)
        try:
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            await hub.disconnect(websocket)

    @app.websocket('/ws/entries')
    async def ws_entries(websocket: WebSocket) -> None:
        """確定・新規登録のたびに入室 JSON を送る."""
        if API_KEY:
            key = websocket.query_params.get('api_key')
            if key != API_KEY:
                await websocket.close(code=4401, reason='Invalid API key')
                return
        await entry_hub.connect(websocket)
        try:
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            await entry_hub.disconnect(websocket)

    @app.websocket('/ws/user_names')
    async def ws_user_names(websocket: WebSocket) -> None:
        """入室通知と同じタイミングで全ユーザー名を送る."""
        if API_KEY:
            key = websocket.query_params.get('api_key')
            if key != API_KEY:
                await websocket.close(code=4401, reason='Invalid API key')
                return
        await user_names_hub.connect(websocket)
        try:
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            await user_names_hub.disconnect(websocket)

    @app.websocket('/ws/rank_order_merge')
    async def ws_rank_order_merge(websocket: WebSocket) -> None:
        """rank-order マージ提案をリアルタイム配信する."""
        if API_KEY:
            key = websocket.query_params.get('api_key')
            if key != API_KEY:
                await websocket.close(code=4401, reason='Invalid API key')
                return
        await rank_order_merge_hub.connect(websocket)
        try:
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            await rank_order_merge_hub.disconnect(websocket)

    @app.websocket('/ws/pca_plot')
    async def ws_pca_plot(websocket: WebSocket) -> None:
        if API_KEY:
            key = websocket.query_params.get('api_key')
            if key != API_KEY:
                await websocket.close(code=4401, reason='Invalid API key')
                return
        await pca_hub.connect(websocket)
        try:
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            await pca_hub.disconnect(websocket)

    @app.get('/api/tracking_debug/stats')
    def tracking_debug_stats(
        x_api_key: str | None = Header(default=None, alias='X-API-Key'),
    ) -> dict:
        """追跡デバッグ画像の送出待ち枚数を返す."""
        _verify_api_key(x_api_key)
        return tracking_debug_hub.stats()

    @app.websocket('/ws/tracking_debug')
    async def ws_tracking_debug(websocket: WebSocket) -> None:
        if API_KEY:
            key = websocket.query_params.get('api_key')
            if key != API_KEY:
                await websocket.close(code=4401, reason='Invalid API key')
                return
        await tracking_debug_hub.connect(websocket)
        try:
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            await tracking_debug_hub.disconnect(websocket)

    @app.websocket('/ws/tracking_debug_stats')
    async def ws_tracking_debug_stats(websocket: WebSocket) -> None:
        if API_KEY:
            key = websocket.query_params.get('api_key')
            if key != API_KEY:
                await websocket.close(code=4401, reason='Invalid API key')
                return
        await tracking_debug_hub.connect_stats(websocket)
        try:
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            await tracking_debug_hub.disconnect_stats(websocket)

    return app


app = create_app()
