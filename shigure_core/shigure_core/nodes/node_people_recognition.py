from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple
import queue
import threading

import cv2
import message_filters
import numpy as np
import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rcl_interfaces.msg import ParameterDescriptor, ParameterType, SetParametersResult, Parameter
from sensor_msgs.msg import CompressedImage
from shigure_core_msgs.msg import (
    FaceRecognitionResult,
    FaceInfo,
    RecognitionHistory,
    DictionaryUpdate,
    FeatureInfo,
    ProfileFeatureAdd,
    RankOrderMergeProposal,
)
from shigure_core_msgs.srv import DecideRankOrderMerge
from std_msgs.msg import Header

import os
import glob
import hashlib
import json
import time
import uuid
from datetime import datetime
from pathlib import Path
from PIL import Image

from shigure_core.nodes.node_image_preview import ImagePreviewNode
from shigure_core.nodes.face_analyzer import (
    DetectedFace,
    FaceAnalyzer,
    FRONTAL_PITCH_THRESHOLD,
    FRONTAL_ROLL_THRESHOLD,
    FRONTAL_YAW_THRESHOLD,
)
from shigure_core.util.face_models_dir import (
    auto_numbered_user_index,
    canonical_user_id,
    face_models_signature,
    get_face_models_dir,
    is_pending_new_user_id,
    is_rank_order_merge_source_user,
    migrate_user_new_directories,
    rename_user_id_on_disk,
    sync_all_user_file_prefixes,
)
from shigure_core.util.pca_model import build_pca_model
from shigure_core.util.rank_order_merge_pending_store import (
    load_pending_proposals,
    pending_dataclass_to_record,
    save_pending_proposals,
)

from sklearn.semi_supervised import LabelPropagation
from collections import Counter

from std_msgs.msg import Header
import faiss

from shigure_core.nodes.people_recognition.unknown_enrollment import (
    DBSCAN_MIN_SAMPLES,
    GALLERY_KNN_K,
    GALLERY_RESCUE_MIN_VOTE_RATIO,
    dbscan_cluster_features,
    find_gallery_user_by_knn,
    select_dense_clusters,
)
from shigure_core.nodes.people_recognition.rank_order_merge import (
    RANK_ORDER_DM_THRESHOLD,
    RANK_ORDER_K,
    GalleryRankOrderGraph,
    build_gallery_rank_order_graph,
    find_merge_plans_for_new_user,
    merge_user_on_disk,
)

# COSINE_THRESHOLD = 0.363
# AdaFace (L2 正規化 512次元) の初期しきい値。スコア分布が ArcFace と違うので
# 実データで取り直すこと。
COSINE_THRESHOLD = 0.4
PROFILE_COSINE_THRESHOLD = 0.4
NORML2_THRESHOLD = 1.128
LP_CONFIDENCE_THRESHOLD = 0.7
MIN_DET_SCORE = 0.4  # 顔検出器(det_score)の採用しきい値の既定。param min_det_score で実行中変更可
# 新規ユーザー候補として未ラベル池へ送る最低特徴数（即 new user にはしない）。
MIN_FEATURES_FOR_NEW_USER = 10
# 1ユーザーあたりの正面特徴・画像の上限。到達後は dictionary_renew で追加保存しない。
MAX_FEATURES_PER_USER = 100
# 未ラベル池の特徴数上限（古いものから破棄してメモリ肥大を防ぐ）。
MAX_UNLABELED_POOL_SIZE = 500

# 顔辞書(face_models)。登録先・追跡ノード・APIの参照先と共通化する。
DIRECTORY = str(get_face_models_dir())
REGISTRATION_MEMO_PATH = os.path.join(DIRECTORY, 'registration_memo.jsonl')
RANK_ORDER_MERGE_MEMO_PATH = os.path.join(
    DIRECTORY, 'rank_order_merge_memo.jsonl'
)
RANK_ORDER_MERGE_PROPOSAL_TOPIC = '/shigure/rank_order_merge_proposal'
DECIDE_RANK_ORDER_MERGE_SERVICE = '/shigure/decide_rank_order_merge'


@dataclass
class _SaveFeaturesJob:
    """ディスク保存・PCA 再学習をバックグラウンドで実行するジョブ."""

    user_name: str
    features_num: list
    route: str
    source: str
    people_id: str
    face_id: str


@dataclass
class _PendingRankOrderMerge:
    """フロント承認待ちの rank-order マージ提案."""

    request_id: str
    trigger_user: str
    source_user: str
    target_user: str
    people_id: str


@dataclass
class _RankOrderMergeFinalizeJob:
    """マージ承認後の辞書再読込・PCA・push（サービス応答後にバックグラウンド実行）."""

    trigger_user: str
    plans: List[Tuple[str, str]]
    executed_merges: list
    decision: str
    request_id: Optional[str] = None
    proposals: Optional[list] = None
    rebuild_pca_only: bool = False


@dataclass
class _RankOrderMergeApprovalJob:
    """承認サービス応答後にディスクマージ・確定処理を行う."""

    pending: _PendingRankOrderMerge
    approve: bool


class PeopleRecognitionNode(ImagePreviewNode):

    def __init__(self):
        super().__init__('people_recognition_node')

        self.recognition_results = {}
        self.feature_num = 1
        self.last_renew_time = time.time()
        self._stall_diag = os.environ.get('SHIGURE_STALL_DIAG', '').lower() in (
            '1', 'true', 'yes',
        )

        self.all_features = {}
        self.all_images = {}
        self.last_recognition_history = None  # 最後に受信したrecognition_history
        # 保存済み特徴・画像のハッシュ集合（クロスユーザー重複登録防止）
        self.saved_feature_hashes = set()
        self.saved_image_hashes = set()
        # unknown バケットの未ラベル池。
        # {feature_num: {'people_id', 'face_id', 'added_at'}}
        # 実体ベクトルは all_features / all_images 側に残し、DBSCAN 後に保存 or 破棄する。
        self.unlabeled_pool = {}

        # 顔登録データ(.npy/.jpg/pca_model)をディスクへ永続化するか。
        # デバッグ窓表示用の is_debug_mode とは独立させる（表示だけしたい/保存だけしたいを分離）。
        # メモリ辞書とディスクを同期するため既定 true。実行中に切替可:
        #   ros2 param set /people_recognition_node save_registration false
        save_registration_descriptor = ParameterDescriptor(
            type=ParameterType.PARAMETER_BOOL,
            description='true のとき新規/更新した顔特徴・画像・PCAモデルをディスクへ保存する。')
        self.declare_parameter('save_registration', True, save_registration_descriptor)
        self.save_registration: bool = \
            self.get_parameter('save_registration').get_parameter_value().bool_value

        # 顔検出器(det_score)の採用しきい値。低いほど小さい/遠い顔も拾うが誤検出は増える
        # （誤検出は照合(COSINE_THRESHOLD)で unknown に落ちるため誤命名リスクは低い）。
        min_det_score_descriptor = ParameterDescriptor(
            type=ParameterType.PARAMETER_DOUBLE,
            description='顔検出器の信頼度(det_score)の採用しきい値。これ未満の顔は照合対象外。')
        self.declare_parameter('min_det_score', MIN_DET_SCORE, min_det_score_descriptor)
        self.min_det_score: float = \
            self.get_parameter('min_det_score').get_parameter_value().double_value

        merge_approval_desc = ParameterDescriptor(
            type=ParameterType.PARAMETER_BOOL,
            description=(
                'true のとき rank-order マージ前にフロントへ提案を出し、'
                '承認後にのみマージする。false なら従来どおり自動マージ。'
            ),
        )
        self.declare_parameter(
            'rank_order_merge_require_approval',
            True,
            merge_approval_desc,
        )
        self.rank_order_merge_require_approval: bool = (
            self.get_parameter('rank_order_merge_require_approval')
            .get_parameter_value()
            .bool_value
        )

        # 基底クラスの _on_set_parameters は上書きせず、専用コールバックを追加登録する。
        self.add_on_set_parameters_callback(self._on_set_parameters_people_recognition)
        self.get_logger().info(
            f'ROS_DOMAIN_ID={os.environ.get("ROS_DOMAIN_ID", "(unset)")}'
        )
        self.get_logger().info('SaveRegistration : ' + str(self.save_registration))
        self.get_logger().info('MinDetScore : ' + str(self.min_det_score))
        self.get_logger().info(
            f'RankOrderMergeRequireApproval : '
            f'{self.rank_order_merge_require_approval}'
        )

        # QoS Settings
        shigure_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)

        # サブスクライバーとパブリッシャーの設定
        self.image_sub = message_filters.Subscriber(self, CompressedImage, '/rs/color/compressed', qos_profile=shigure_qos)
        self.sync = message_filters.TimeSynchronizer([self.image_sub], 10)
        self.sync.registerCallback(self.callback)

        self.recognition_history_sub = self.create_subscription(RecognitionHistory, '/shigure/recognition_history', self.callback_recognition_history, 10)
        self.profile_feature_add_sub = self.create_subscription(
            ProfileFeatureAdd, '/profile_feature_add', self.callback_profile_feature_add, 10
        )
        
        self.publisher = self.create_publisher(FaceRecognitionResult, '/face_recognition/results', 10)
        self.update_pub = self.create_publisher(DictionaryUpdate, '/dictionary_update', 10)
        # 描画ノード (node_feature_plot) 用に特徴ベクトルを配信
        self.feature_pub = self.create_publisher(FeatureInfo, '/feature_info', 10)
        self._rank_order_merge_proposal_pub = self.create_publisher(
            RankOrderMergeProposal,
            RANK_ORDER_MERGE_PROPOSAL_TOPIC,
            10,
        )
        self.create_subscription(
            RankOrderMergeProposal,
            RANK_ORDER_MERGE_PROPOSAL_TOPIC,
            self._on_rank_order_merge_proposal_msg,
            10,
        )
        self.create_service(
            DecideRankOrderMerge,
            DECIDE_RANK_ORDER_MERGE_SERVICE,
            self._handle_decide_rank_order_merge,
        )
        self._pending_rank_order_merges: Dict[str, _PendingRankOrderMerge] = {}

        # モデルロード #############################################################
        self.face_analyzer = FaceAnalyzer()
        if not self.face_analyzer.available:
            raise RuntimeError("insightface or onnxruntime is not installed")

        # 特徴を読み込む（手動でディスクの user_* を消した場合は照合前に再同期する）
        self.dictionary = {}
        self.profile_dictionary = {}
        # ディスク由来のユーザー集合。ディレクトリ削除時にメモリから落とす判定に使う。
        self._disk_backed_users = set()
        self._face_models_signature = None
        self._rank_order_graph: Optional[GalleryRankOrderGraph] = None
        self._dict_lock = threading.Lock()
        self.reload_dictionary_from_disk(force=True)

        # people_idとuser_idの対応付け用辞書
        self.user_id_map = {}

        # 辞書更新・特徴保存はカメラコールバックと分離（確定通知は先、保存は遅延可）。
        self._renew_queue: queue.Queue[Optional[RecognitionHistory]] = queue.Queue(maxsize=1)
        self._save_queue: queue.Queue[Optional[_SaveFeaturesJob]] = queue.Queue()
        self._merge_finalize_queue: queue.Queue[
            Optional[_RankOrderMergeFinalizeJob]
        ] = queue.Queue()
        self._merge_approval_queue: queue.Queue[
            Optional[_RankOrderMergeApprovalJob]
        ] = queue.Queue()
        self._background_stop = threading.Event()
        self._background_thread = threading.Thread(
            target=self._background_worker_loop,
            name='people_recognition_background',
            daemon=True,
        )
        self._background_thread.start()

        self._restore_rank_order_merge_pending_from_disk()
        self._rank_order_merge_restore_timer = self.create_timer(
            2.0,
            self._republish_restored_rank_order_merge_proposals,
        )

    def destroy_node(self) -> bool:
        self._shutdown_background_workers()
        return super().destroy_node()

    def _shutdown_background_workers(self) -> None:
        if self._background_stop.is_set():
            return
        self._background_stop.set()
        self._save_queue.put(None)
        self._merge_finalize_queue.put(None)
        self._merge_approval_queue.put(None)
        try:
            self._renew_queue.put_nowait(None)
        except queue.Full:
            try:
                self._renew_queue.get_nowait()
            except queue.Empty:
                pass
            self._renew_queue.put_nowait(None)
        self._background_thread.join(timeout=3.0)

    def _schedule_dictionary_renew(self, history_msg: Optional[RecognitionHistory]) -> None:
        """辞書更新・DBSCAN をバックグラウンドへ送る（最新1件だけ保持）。"""
        try:
            self._renew_queue.put_nowait(history_msg)
        except queue.Full:
            try:
                self._renew_queue.get_nowait()
            except queue.Empty:
                pass
            self._renew_queue.put_nowait(history_msg)

    def _enqueue_save_features_job(self, job: _SaveFeaturesJob) -> None:
        self._save_queue.put(job)

    def _enqueue_rank_order_merge_finalize(
        self,
        job: _RankOrderMergeFinalizeJob,
    ) -> None:
        self._log_rank_order_merge_step(
            'finalize_job_enqueued',
            request_id=job.request_id,
            decision=job.decision,
            executed=len(job.executed_merges),
            rebuild_pca_only=job.rebuild_pca_only,
        )
        self._merge_finalize_queue.put(job)

    def _enqueue_rank_order_merge_approval(
        self,
        job: _RankOrderMergeApprovalJob,
    ) -> None:
        pending = job.pending
        self._log_rank_order_merge_step(
            'approval_job_enqueued',
            request_id=pending.request_id,
            approve=job.approve,
            pair=f'{pending.source_user}->{pending.target_user}',
        )
        self._merge_approval_queue.put(job)

    def _log_rank_order_merge_step(
        self,
        step: str,
        *,
        request_id: Optional[str] = None,
        **fields: object,
    ) -> None:
        """マージパイプラインの段階ログ（どこで止まったか切り分け用）。"""
        parts = [f'[rank_order] merge step {step}']
        if request_id:
            parts.append(f'request_id={request_id}')
        for key, value in fields.items():
            parts.append(f'{key}={value}')
        self.get_logger().info(' '.join(parts))

    def _run_rank_order_merge_approval_job(
        self,
        job: _RankOrderMergeApprovalJob,
    ) -> None:
        """ディスクマージと finalize をサービス応答後に実行する."""
        pending = job.pending
        request_id = pending.request_id
        plans = [(pending.source_user, pending.target_user)]
        action = 'approve' if job.approve else 'reject'
        self.get_logger().info(
            f'[rank_order] merge decision background {action} starting '
            f'{pending.source_user} -> {pending.target_user} '
            f'request_id={request_id}'
        )
        try:
            if job.approve:
                self._log_rank_order_merge_step(
                    'disk_merge_call',
                    request_id=request_id,
                    source=pending.source_user,
                    target=pending.target_user,
                )
                row = self._merge_single_user_on_disk(
                    pending.source_user,
                    pending.target_user,
                    request_id=request_id,
                )
                self._log_rank_order_merge_step(
                    'disk_merge_returned',
                    request_id=request_id,
                    had_changes=row is not None,
                )
                if row is None:
                    self._log_rank_order_merge_step(
                        'canonicalize_no_merge',
                        request_id=request_id,
                        user=pending.source_user,
                    )
                    self._canonicalize_pending_user_on_disk(
                        pending.source_user,
                        pending.people_id,
                    )
                    self._enqueue_rank_order_merge_finalize(
                        _RankOrderMergeFinalizeJob(
                            trigger_user=pending.trigger_user,
                            plans=plans,
                            executed_merges=[],
                            decision='approved_no_changes',
                            request_id=request_id,
                            rebuild_pca_only=True,
                        ),
                    )
                    return
                self._enqueue_rank_order_merge_finalize(
                    _RankOrderMergeFinalizeJob(
                        trigger_user=pending.trigger_user,
                        plans=plans,
                        executed_merges=[row],
                        decision='executed_approved',
                        request_id=request_id,
                    ),
                )
                return

            self._log_rank_order_merge_step(
                'reject_canonicalize',
                request_id=request_id,
                user=pending.source_user,
            )
            self._canonicalize_pending_user_on_disk(
                pending.source_user,
                pending.people_id,
            )
            self._enqueue_rank_order_merge_finalize(
                _RankOrderMergeFinalizeJob(
                    trigger_user=pending.trigger_user,
                    plans=plans,
                    executed_merges=[],
                    decision='rejected',
                    request_id=request_id,
                    rebuild_pca_only=True,
                ),
            )
            self.get_logger().info(
                f'[rank_order] merge rejected {pending.source_user} -> '
                f'{pending.target_user} request_id={request_id}'
            )
        except Exception as exc:
            self.get_logger().error(
                f'[rank_order] background approval job failed: {exc}'
            )

    def _run_rank_order_merge_finalize_job(
        self,
        job: _RankOrderMergeFinalizeJob,
    ) -> None:
        request_id = job.request_id
        self._log_rank_order_merge_step(
            'finalize_job_start',
            request_id=request_id,
            decision=job.decision,
        )
        try:
            if job.executed_merges:
                self._finalize_rank_order_merge(
                    job.trigger_user,
                    job.plans,
                    job.executed_merges,
                    decision=job.decision,
                    request_id=job.request_id,
                    proposals=job.proposals,
                )
            else:
                if job.rebuild_pca_only:
                    self._log_rank_order_merge_step(
                        'pca_rebuild_start',
                        request_id=request_id,
                        reason=job.decision,
                    )
                    self.rebuild_pca_model_on_disk(
                        merge_request_id=request_id,
                    )
                    self._log_rank_order_merge_step(
                        'pca_rebuild_done',
                        request_id=request_id,
                    )
                self._log_rank_order_merge_step(
                    'memo_append_start',
                    request_id=request_id,
                )
                self.append_rank_order_merge_memo(
                    trigger_user=job.trigger_user,
                    plans=job.plans,
                    executed_merges=job.executed_merges,
                    decision=job.decision,
                    request_id=job.request_id,
                    proposals=job.proposals,
                )
                self._log_rank_order_merge_step(
                    'memo_append_done',
                    request_id=request_id,
                )
            self._log_rank_order_merge_step(
                'finalize_job_done',
                request_id=request_id,
                decision=job.decision,
            )
        except Exception as exc:
            self.get_logger().error(
                f'[rank_order] background finalize failed: {exc}'
            )

    def _run_save_features_job(self, job: _SaveFeaturesJob) -> None:
        try:
            saved = self.save_features_for_user(
                job.user_name,
                job.features_num,
                route=job.route,
                source=job.source,
                people_id=job.people_id,
                face_id=job.face_id,
            )
            if saved > 0:
                merged = False
                user_name = job.user_name
                if self.save_registration and is_rank_order_merge_source_user(
                    user_name
                ):
                    self._rank_order_graph = None
                    plans = self._plan_rank_order_merge(user_name)
                    if plans and self.rank_order_merge_require_approval:
                        self._offer_rank_order_merge_approval(
                            user_name,
                            plans,
                            job.people_id,
                        )
                    elif plans:
                        merged = self._execute_rank_order_merge_plans(
                            user_name,
                            plans,
                        )
                if not merged:
                    if self.save_registration and is_pending_new_user_id(
                        user_name
                    ):
                        if not self._has_pending_rank_order_merge(user_name):
                            user_name = self._canonicalize_pending_user_on_disk(
                                user_name,
                                job.people_id,
                            )
                    self.rebuild_pca_model_on_disk()
        except Exception as exc:
            self.get_logger().error(
                f'Background feature save failed for {job.user_name}: {exc}'
            )

    def _get_rank_order_graph(self) -> GalleryRankOrderGraph:
        """face_models 構成が変わるまで rank-order グラフを再利用する."""
        signature = face_models_signature(DIRECTORY)
        cached = self._rank_order_graph
        if cached is not None and cached.signature == signature:
            return cached
        graph = build_gallery_rank_order_graph(Path(DIRECTORY))
        self._rank_order_graph = graph
        return graph

    def _plan_rank_order_merge(
        self,
        trigger_user: str,
    ) -> List[Tuple[str, str]]:
        """user_N 保存後の rank-order マージ計画を返す."""
        try:
            graph = self._get_rank_order_graph()
            plans = find_merge_plans_for_new_user(
                Path(DIRECTORY),
                trigger_user,
                graph=graph,
            )
        except Exception as exc:
            self.get_logger().error(
                f'[rank_order] plan failed for {trigger_user}: {exc}'
            )
            return []
        if not plans:
            self.get_logger().info(
                f'[rank_order] no merge for {trigger_user}'
            )
        return plans

    def _sync_pending_rank_order_merges_to_disk(self) -> None:
        """承認待ちキューを face_models/rank_order_merge_pending.json へ保存."""
        with self._dict_lock:
            records = [
                pending_dataclass_to_record(
                    request_id=p.request_id,
                    trigger_user=p.trigger_user,
                    source_user=p.source_user,
                    target_user=p.target_user,
                    people_id=p.people_id,
                )
                for p in self._pending_rank_order_merges.values()
            ]
        try:
            save_pending_proposals(DIRECTORY, records)
        except Exception as exc:
            self.get_logger().error(
                f'[rank_order] failed to persist pending proposals: {exc}'
            )

    def _restore_rank_order_merge_pending_from_disk(self) -> None:
        """再起動後にディスク上の承認待ちをメモリへ復元する."""
        try:
            records = load_pending_proposals(DIRECTORY)
        except Exception as exc:
            self.get_logger().error(
                f'[rank_order] failed to load pending proposals: {exc}'
            )
            return
        if not records:
            return
        with self._dict_lock:
            for row in records:
                rid = row['request_id']
                if rid in self._pending_rank_order_merges:
                    continue
                self._pending_rank_order_merges[rid] = _PendingRankOrderMerge(
                    request_id=rid,
                    trigger_user=row['trigger_user'],
                    source_user=row['source_user'],
                    target_user=row['target_user'],
                    people_id=row.get('people_id', ''),
                )
        self.get_logger().info(
            f'[rank_order] restored {len(records)} pending proposal(s) from disk'
        )

    def _republish_restored_rank_order_merge_proposals(self) -> None:
        """API 再接続向けに復元済み提案を topic へ再送する（起動後1回）."""
        if getattr(self, '_rank_order_merge_restore_timer', None) is not None:
            self._rank_order_merge_restore_timer.cancel()
            self._rank_order_merge_restore_timer = None
        with self._dict_lock:
            pending_list = list(self._pending_rank_order_merges.values())
        if not pending_list:
            return
        stamp = self.get_clock().now().to_msg()
        for pending in pending_list:
            msg = RankOrderMergeProposal()
            msg.header = Header(stamp=stamp)
            msg.request_id = pending.request_id
            msg.trigger_user = pending.trigger_user
            msg.source_user = pending.source_user
            msg.target_user = pending.target_user
            self._rank_order_merge_proposal_pub.publish(msg)
        self.get_logger().info(
            f'[rank_order] republished {len(pending_list)} pending proposal(s)'
        )

    def _has_pending_rank_order_merge(self, source_user: str) -> bool:
        with self._dict_lock:
            return any(
                p.source_user == source_user
                for p in self._pending_rank_order_merges.values()
            )

    def _has_pending_rank_order_merge_pair(
        self,
        source_user: str,
        target_user: str,
    ) -> bool:
        """同一 (source, target) の承認待ちが既にあるか."""
        with self._dict_lock:
            return self._pending_merge_pair_exists_locked(
                self._pending_rank_order_merges,
                source_user,
                target_user,
            )

    @staticmethod
    def _pending_merge_pair_exists_locked(
        pending_map: Dict[str, _PendingRankOrderMerge],
        source_user: str,
        target_user: str,
    ) -> bool:
        return any(
            p.source_user == source_user and p.target_user == target_user
            for p in pending_map.values()
        )

    def _remember_rank_order_merge_proposal(
        self,
        msg: RankOrderMergeProposal,
    ) -> bool:
        """提案を承認待ちキューへ載せる（未登録の request_id のみ）."""
        request_id = (msg.request_id or '').strip()
        if not request_id:
            return False
        source_user = (msg.source_user or '').strip()
        target_user = (msg.target_user or '').strip()
        if not source_user or not target_user or source_user == target_user:
            return False
        with self._dict_lock:
            if request_id in self._pending_rank_order_merges:
                return False
            if self._pending_merge_pair_exists_locked(
                self._pending_rank_order_merges,
                source_user,
                target_user,
            ):
                self.get_logger().info(
                    f'[rank_order] ignore duplicate merge proposal '
                    f'{source_user} -> {target_user} request_id={request_id}'
                )
                return False
            self._pending_rank_order_merges[request_id] = _PendingRankOrderMerge(
                request_id=request_id,
                trigger_user=(msg.trigger_user or '').strip() or source_user,
                source_user=source_user,
                target_user=target_user,
                people_id='',
            )
        self.get_logger().info(
            f'[rank_order] merge proposal queued {source_user} -> '
            f'{target_user} request_id={request_id}'
        )
        self._sync_pending_rank_order_merges_to_disk()
        return True

    def _on_rank_order_merge_proposal_msg(
        self,
        msg: RankOrderMergeProposal,
    ) -> None:
        """外部または自ノード発行の提案を承認待ちへ登録する（API/手動テスト用も含む）."""
        self._remember_rank_order_merge_proposal(msg)

    def _offer_rank_order_merge_approval(
        self,
        trigger_user: str,
        plans: List[Tuple[str, str]],
        people_id: str,
    ) -> None:
        """マージ計画をフロントへ提案し、承認待ちキューへ載せる."""
        proposals: list = []
        stamp = self.get_clock().now().to_msg()
        seen_pairs: Set[Tuple[str, str]] = set()
        with self._dict_lock:
            for source_user, target_user in plans:
                if source_user == target_user:
                    continue
                pair = (source_user, target_user)
                if pair in seen_pairs:
                    continue
                if self._pending_merge_pair_exists_locked(
                    self._pending_rank_order_merges,
                    source_user,
                    target_user,
                ):
                    self.get_logger().info(
                        f'[rank_order] skip duplicate merge proposal '
                        f'{source_user} -> {target_user} (already pending)'
                    )
                    continue
                seen_pairs.add(pair)
                request_id = str(uuid.uuid4())
                pending = _PendingRankOrderMerge(
                    request_id=request_id,
                    trigger_user=trigger_user,
                    source_user=source_user,
                    target_user=target_user,
                    people_id=people_id,
                )
                self._pending_rank_order_merges[request_id] = pending
                msg = RankOrderMergeProposal()
                msg.header = Header(stamp=stamp)
                msg.request_id = request_id
                msg.trigger_user = trigger_user
                msg.source_user = source_user
                msg.target_user = target_user
                self._rank_order_merge_proposal_pub.publish(msg)
                proposals.append({
                    'request_id': request_id,
                    'source_user': source_user,
                    'target_user': target_user,
                })
                self.get_logger().info(
                    f'[rank_order] merge proposal {source_user} -> '
                    f'{target_user} request_id={request_id}'
                )
        if proposals:
            self._sync_pending_rank_order_merges_to_disk()
            offered_plans = [
                (p['source_user'], p['target_user']) for p in proposals
            ]
            self.append_rank_order_merge_memo(
                trigger_user=trigger_user,
                plans=offered_plans,
                executed_merges=[],
                decision='awaiting_approval',
                proposals=proposals,
            )

    def _merge_single_user_on_disk(
        self,
        source_user: str,
        target_user: str,
        *,
        request_id: Optional[str] = None,
    ) -> Optional[dict]:
        """1組の (source, target) をディスク上でマージする."""
        if source_user == target_user:
            return None

        def _disk_step(step: str, **fields: object) -> None:
            self._log_rank_order_merge_step(
                step,
                request_id=request_id,
                source=source_user,
                target=target_user,
                **fields,
            )

        try:
            moved, discarded, archive_dir = merge_user_on_disk(
                Path(DIRECTORY),
                source_user,
                target_user,
                max_frontal=MAX_FEATURES_PER_USER,
                log_step=_disk_step,
            )
        except Exception as exc:
            self.get_logger().error(
                f'[rank_order] merge {source_user} -> {target_user} '
                f'failed: {exc}'
            )
            return None
        if moved == 0 and discarded == 0:
            self.get_logger().info(
                f'[rank_order] skip disk merge {source_user} -> '
                f'{target_user} (empty source)'
            )
            return None
        self.get_logger().info(
            f'[rank_order] merged {source_user} -> {target_user} '
            f'(moved={moved}, discarded={discarded}, '
            f'archive={archive_dir})'
        )
        return {
            'source_user': source_user,
            'target_user': target_user,
            'moved_frontal': moved,
            'discarded_frontal': discarded,
            'discard_archive_dir': archive_dir,
        }

    def _finalize_rank_order_merge(
        self,
        trigger_user: str,
        plans: List[Tuple[str, str]],
        executed_merges: list,
        *,
        decision: str,
        request_id: Optional[str] = None,
        proposals: Optional[list] = None,
    ) -> None:
        """マージ後の辞書再読込・メモ."""
        if executed_merges:
            self._log_rank_order_merge_step(
                'memory_evict_sources',
                request_id=request_id,
                sources=[s for s, _ in plans],
            )
            with self._dict_lock:
                for source_user, _ in plans:
                    self.dictionary.pop(source_user, None)
                    self.profile_dictionary.pop(source_user, None)
                    self._disk_backed_users.discard(source_user)
            # reload は内部で _dict_lock を取るため、ここで lock を保持しない（再入デッドロック防止）。
            self._log_rank_order_merge_step(
                'dict_reload_start',
                request_id=request_id,
            )
            self.reload_dictionary_from_disk(force=True)
            self._log_rank_order_merge_step(
                'dict_reload_done',
                request_id=request_id,
            )
            with self._dict_lock:
                self._rank_order_graph = None
            self._log_rank_order_merge_step(
                'pca_rebuild_start',
                request_id=request_id,
                reason=decision,
            )
            self.rebuild_pca_model_on_disk(merge_request_id=request_id)
            self._log_rank_order_merge_step(
                'pca_rebuild_done',
                request_id=request_id,
            )
            self.get_logger().info(
                f'[rank_order] dictionary reloaded after merge '
                f'(trigger={trigger_user})'
            )
        self._log_rank_order_merge_step(
            'memo_append_start',
            request_id=request_id,
            decision=decision,
        )
        self.append_rank_order_merge_memo(
            trigger_user=trigger_user,
            plans=plans,
            executed_merges=executed_merges,
            decision=decision,
            request_id=request_id,
            proposals=proposals,
        )
        self._log_rank_order_merge_step(
            'memo_append_done',
            request_id=request_id,
        )

    def _execute_rank_order_merge_plans(
        self,
        trigger_user: str,
        plans: List[Tuple[str, str]],
    ) -> bool:
        """rank-order 計画を即時マージする（自動マージモード）."""
        executed_merges: list = []
        for source_user, target_user in plans:
            row = self._merge_single_user_on_disk(source_user, target_user)
            if row is not None:
                executed_merges.append(row)
        if not executed_merges:
            return False
        self._finalize_rank_order_merge(
            trigger_user,
            plans,
            executed_merges,
            decision='executed_auto',
        )
        return True

    def _handle_decide_rank_order_merge(
        self,
        request: DecideRankOrderMerge.Request,
        response: DecideRankOrderMerge.Response,
    ) -> DecideRankOrderMerge.Response:
        """フロント承認 / 拒否を受け取りマージする."""
        request_id = (request.request_id or '').strip()
        approve = bool(request.approve)
        if not request_id:
            self.get_logger().warn(
                '[rank_order] merge decision rejected: request_id is required'
            )
            response.success = False
            response.message = 'request_id is required'
            return response
        with self._dict_lock:
            pending = self._pending_rank_order_merges.pop(request_id, None)
        if pending is None:
            self.get_logger().warn(
                f'[rank_order] merge decision failed: unknown request_id='
                f'{request_id} approve={approve}'
            )
            response.success = False
            response.message = f'unknown request_id: {request_id}'
            return response
        action = 'approve' if approve else 'reject'
        self.get_logger().info(
            f'[rank_order] merge decision received {action} '
            f'{pending.source_user} -> {pending.target_user} '
            f'request_id={request_id} (queued background)'
        )
        self._log_rank_order_merge_step(
            'sync_pending_json_start',
            request_id=request_id,
        )
        self._sync_pending_rank_order_merges_to_disk()
        self._log_rank_order_merge_step(
            'sync_pending_json_done',
            request_id=request_id,
        )
        self._enqueue_rank_order_merge_approval(
            _RankOrderMergeApprovalJob(
                pending=pending,
                approve=approve,
            ),
        )
        response.success = True
        response.message = 'merged' if approve else 'rejected'
        return response

    def _background_worker_loop(self) -> None:
        while not self._background_stop.is_set():
            handled = False
            try:
                save_job = self._save_queue.get(timeout=0.05)
            except queue.Empty:
                pass
            else:
                if save_job is None:
                    break
                self._run_save_features_job(save_job)
                handled = True

            try:
                approval_job = self._merge_approval_queue.get_nowait()
            except queue.Empty:
                pass
            else:
                if approval_job is None:
                    break
                pending = approval_job.pending
                self._log_rank_order_merge_step(
                    'approval_job_dequeued',
                    request_id=pending.request_id,
                    approve=approval_job.approve,
                )
                self._run_rank_order_merge_approval_job(approval_job)
                self._log_rank_order_merge_step(
                    'approval_job_finished',
                    request_id=pending.request_id,
                )
                handled = True

            try:
                finalize_job = self._merge_finalize_queue.get_nowait()
            except queue.Empty:
                pass
            else:
                if finalize_job is None:
                    break
                self._log_rank_order_merge_step(
                    'finalize_job_dequeued',
                    request_id=finalize_job.request_id,
                    decision=finalize_job.decision,
                )
                self._run_rank_order_merge_finalize_job(finalize_job)
                handled = True

            try:
                history = self._renew_queue.get_nowait()
            except queue.Empty:
                pass
            else:
                if self._background_stop.is_set() and history is None:
                    break
                if history is not None:
                    if self._stall_diag:
                        self.get_logger().warn(
                            f'[stall_diag] dictionary_renew_scheduled t_mono={time.monotonic():.3f}'
                        )
                    self.dictionary_renew(history)
                self.process_unlabeled_pool_dbscan()
                handled = True

            if not handled:
                time.sleep(0.02)

    @staticmethod
    def _load_dictionaries_from_disk():
        """face_models から正面・横顔辞書を読み込む."""
        dictionary = {}
        profile_dictionary = {}
        user_dirs = glob.glob(os.path.join(DIRECTORY, 'user_*'))
        for user_dir in user_dirs:
            user_id = os.path.basename(user_dir)
            features = []
            for file in glob.glob(os.path.join(user_dir, '*.npy')):
                feature = np.load(file)
                features.append(np.squeeze(feature))
            if features:
                dictionary[user_id] = features

            profile_dir = os.path.join(user_dir, 'profile')
            profile_features = []
            if os.path.isdir(profile_dir):
                for file in glob.glob(os.path.join(profile_dir, '*.npy')):
                    feature = np.load(file)
                    profile_features.append(np.squeeze(feature).astype('float32'))
            if profile_features:
                profile_dictionary[user_id] = profile_features
        return dictionary, profile_dictionary

    def reload_dictionary_from_disk(self, force: bool = False) -> bool:
        """ディスクの face_models をメモリ辞書へ反映する.

        - ディスク上の user_* は内容をディスク基準で置き換える
        - ディスクから消えたユーザーはメモリからも削除する
        - save_registration=false などでディスクに無いメモリ専用ユーザーは残す
        - ディレクトリ名とファイル接頭辞の不一致（手動リネーム後の user_newN_*）を揃える
        """
        signature = face_models_signature(DIRECTORY)
        if not force and signature == self._face_models_signature:
            return False

        migrated = migrate_user_new_directories(DIRECTORY)
        if migrated:
            pairs = ', '.join(f'{a}->{b}' for a, b in migrated)
            self.get_logger().info(
                f'[dict_sync] migrated pending user dirs: {pairs}'
            )

        # user_new1 → user_aono のようにディレクトリだけ変えた場合、中の
        # user_new1_*.npy/.jpg もディレクトリ名に合わせてリネームする。
        renamed = sync_all_user_file_prefixes(DIRECTORY)
        if renamed:
            self.get_logger().info(
                f'[dict_sync] renamed {renamed} file(s) to match user dir names'
            )
            signature = face_models_signature(DIRECTORY)

        disk_dictionary, disk_profile = self._load_dictionaries_from_disk()
        with self._dict_lock:
            disk_users = set(disk_dictionary.keys()) | set(disk_profile.keys())
            previous_disk_users = set(self._disk_backed_users)
            removed_users = previous_disk_users - disk_users

            # ディスク由来だったが今はディレクトリが無いユーザーをメモリから除去する
            for user_id in removed_users:
                self.dictionary.pop(user_id, None)
                self.profile_dictionary.pop(user_id, None)

            # ディスク上のユーザーはディスク内容で上書き（追加含む）
            for user_id, features in disk_dictionary.items():
                self.dictionary[user_id] = features
            for user_id, features in disk_profile.items():
                self.profile_dictionary[user_id] = features
            # 正面が無く横顔だけ残っているケース向けに profile も掃除
            for user_id in list(self.profile_dictionary.keys()):
                if (
                    user_id in previous_disk_users
                    and user_id not in disk_profile
                    and user_id not in disk_dictionary
                ):
                    self.profile_dictionary.pop(user_id, None)

            self._disk_backed_users = disk_users
            self._face_models_signature = signature

            if removed_users:
                self.get_logger().info(
                    f'[dict_sync] removed from memory: {sorted(removed_users)}'
                )
            self.get_logger().info(
                f'[dict_sync] disk users={sorted(self._disk_backed_users)} '
                f'memory users={sorted(self.dictionary.keys())}'
            )
            self.rebuild_saved_hashes()
        return True

    def _on_set_parameters_people_recognition(self, params: List[Parameter]) -> SetParametersResult:
        """save_registration の実行時変更を反映する（他パラメータは基底コールバックが処理）。"""
        for param in params:
            if param.name == 'save_registration':
                self.save_registration = param.value
                self.get_logger().info('SaveRegistration : ' + str(self.save_registration))
            elif param.name == 'min_det_score':
                self.min_det_score = param.value
                self.get_logger().info('MinDetScore : ' + str(self.min_det_score))
            elif param.name == 'rank_order_merge_require_approval':
                self.rank_order_merge_require_approval = bool(param.value)
                self.get_logger().info(
                    'RankOrderMergeRequireApproval : '
                    f'{self.rank_order_merge_require_approval}'
                )
        return SetParametersResult(successful=True)

    def rebuild_pca_model_on_disk(
        self,
        *,
        merge_request_id: Optional[str] = None,
    ) -> None:
        """Rebuild pca_model.pkl from face_models (after new user saved to disk)."""
        if not self.save_registration:
            if merge_request_id:
                self._log_rank_order_merge_step(
                    'pca_rebuild_skipped',
                    request_id=merge_request_id,
                    reason='save_registration=false',
                )
            return
        if merge_request_id:
            self._log_rank_order_merge_step(
                'pca_build_running',
                request_id=merge_request_id,
            )
        result = build_pca_model(Path(DIRECTORY), Path(DIRECTORY) / 'pca_model.pkl')
        if merge_request_id:
            self._log_rank_order_merge_step(
                'pca_build_finished',
                request_id=merge_request_id,
                success=result.success,
            )
        if result.success:
            self.get_logger().info(f'[PCA] {result.message}')
        else:
            self.get_logger().warn(f'[PCA] rebuild skipped: {result.message}')

    def _ensure_profile_user_entry(self, user_id):
        if user_id not in self.profile_dictionary:
            self.profile_dictionary[user_id] = []

    def add_profile_feature(self, user_name, embedding, face_image=None):
        """横顔特徴を profile_dictionary とディスクに追加（照合辞書の正）。"""
        if not user_name or not user_name.startswith('user'):
            return

        embedding = np.asarray(embedding, dtype=np.float32).reshape(-1)
        self._ensure_profile_user_entry(user_name)
        self.profile_dictionary[user_name].append(embedding)
        self.get_logger().info(
            f'Added profile feature: user_id={user_name}, '
            f'total={len(self.profile_dictionary[user_name])}'
        )

        if not self.save_registration:
            return

        profile_dir = os.path.join(DIRECTORY, user_name, 'profile')
        os.makedirs(profile_dir, exist_ok=True)
        existing = glob.glob(os.path.join(profile_dir, '*.npy'))
        idx = len(existing) + 1
        feature_path = os.path.join(profile_dir, f'{user_name}_profile_{idx}.npy')
        np.save(feature_path, embedding)
        self.get_logger().info(f'Saved profile feature: {feature_path}')

        if face_image is not None:
            image_path = os.path.join(profile_dir, f'{user_name}_profile_{idx}.jpg')
            cv2.imwrite(image_path, face_image)
            self.get_logger().info(f'Saved profile image: {image_path}')
        self._disk_backed_users.add(user_name)
        self._face_models_signature = face_models_signature(DIRECTORY)

    def callback_profile_feature_add(self, msg: ProfileFeatureAdd):
        face_image = None
        if msg.face_image.data:
            try:
                face_image = self.bridge.compressed_imgmsg_to_cv2(msg.face_image)
            except Exception as exc:
                self.get_logger().warn(f'Failed to decode profile face image: {exc}')
        self.add_profile_feature(msg.user_id, msg.embedding, face_image)

    # 特徴ベクトルを正規化
    def normalize_features(self, features):
        features = np.array(features).astype('float32')
        faiss.normalize_L2(features)  # Faissのnormalize_L2で正規化
        return features
    
    # Faissインデックス作成
    def create_faiss_index(self, features):
        # 特徴ベクトルを正規化
        features = self.normalize_features(features)
        
        # FaissのIndexFlatIP（内積）を使用
        index = faiss.IndexFlatIP(features.shape[1])  # IPは内積（コサイン類似度に対応）
        
        # 特徴ベクトルをインデックスに追加
        index.add(features)
        
        return index

    def matching(self, feature1, dictionary, threshold=COSINE_THRESHOLD):
        """Faissを使ってクエリ特徴と最も類似するユーザーを探す"""
        # 手動でディスク上の user_* を削除/変更した場合にメモリへ反映する
        self.reload_dictionary_from_disk(force=False)

        # 辞書内のすべての特徴ベクトルを取り出す
        features_list = []
        user_ids = []
        query_dim = np.asarray(feature1, dtype=np.float32).reshape(-1).shape[0]
        skipped_dim = 0

        with self._dict_lock:
            for user_id, features in dictionary.items():
                for feature in features:
                    feature_vec = np.squeeze(np.asarray(feature, dtype=np.float32))
                    if feature_vec.shape[0] != query_dim:
                        skipped_dim += 1
                        continue
                    features_list.append(feature_vec)
                    user_ids.append(user_id)  # ユーザーIDを対応付けて追加

            if skipped_dim:
                self.get_logger().warn(
                    f'Skipped {skipped_dim} dictionary feature(s) with dim != {query_dim}'
                )

            if not features_list:
                return "unknown", 0.0

            # Faissインデックス作成（正規化された特徴ベクトルを使う）
            index = self.create_faiss_index(features_list)

            # クエリ特徴ベクトルを用意
            query_feature = np.array(feature1).astype('float32').reshape(1, -1)
            faiss.normalize_L2(query_feature)

            distances, indices = index.search(query_feature, 1)
            best_score = distances[0][0]
            best_index = indices[0][0]

            if best_score > threshold:
                best_user_id = user_ids[best_index]
                return best_user_id, float(best_score)
            return "unknown", 0.0

    def generate_new_user_name(self, dictionary):
        """未使用の user_N 名を返す（最大番号+1。欠番があっても衝突しない）."""
        max_idx = 0
        for key in dictionary.keys():
            if is_pending_new_user_id(key):
                suffix = key[len('user_new'):]
                if suffix.isdigit():
                    max_idx = max(max_idx, int(suffix))
                continue
            numbered = auto_numbered_user_index(key)
            if numbered is not None:
                max_idx = max(max_idx, numbered)
        base = Path(DIRECTORY)
        if base.is_dir():
            for user_dir in base.glob('user_*'):
                if not user_dir.is_dir():
                    continue
                numbered = auto_numbered_user_index(user_dir.name)
                if numbered is not None:
                    max_idx = max(max_idx, numbered)
        return f'user_{max_idx + 1}'

    def _rename_user_in_dictionary(self, old_id: str, new_id: str) -> None:
        """メモリ辞書の user_id キーを差し替える."""
        with self._dict_lock:
            if old_id in self.dictionary:
                self.dictionary[new_id] = self.dictionary.pop(old_id)
            if old_id in self.profile_dictionary:
                self.profile_dictionary[new_id] = self.profile_dictionary.pop(
                    old_id
                )
            self._disk_backed_users.discard(old_id)
            self._disk_backed_users.add(new_id)

    def _canonicalize_pending_user_on_disk(
        self,
        user_name: str,
        people_id: str,
    ) -> str:
        """user_newN ディレクトリを user_N へリネームし、辞書・確定通知を更新する."""
        canonical = canonical_user_id(user_name)
        if canonical == user_name:
            return user_name
        if not rename_user_id_on_disk(DIRECTORY, user_name, canonical):
            self.get_logger().warn(
                f'[dict_renew] skip canonicalize {user_name} -> {canonical} '
                '(directory missing or target exists)'
            )
            return user_name

        self.get_logger().info(
            f'[dict_renew] canonicalized on disk: {user_name} -> {canonical}'
        )
        self._rename_user_in_dictionary(user_name, canonical)
        self._face_models_signature = face_models_signature(DIRECTORY)
        self._rank_order_graph = None
        if people_id and ',' not in people_id:
            self.update_dictionary(people_id, canonical)
        return canonical

    def gallery_rescue_decide(
        self,
        features: np.ndarray,
        people_id: str = '',
        face_id: str = '',
        threshold: float = COSINE_THRESHOLD,
        k: int = GALLERY_KNN_K,
        min_vote_ratio: float = GALLERY_RESCUE_MIN_VOTE_RATIO,
    ) -> str:
        """ギャラリー救済判定。閾値超え票があれば既存 user_id を返す."""
        pid = people_id or '?'
        fid = face_id or '?'
        user_id, info = find_gallery_user_by_knn(
            features,
            self.dictionary,
            threshold=threshold,
            k=k,
            min_vote_ratio=min_vote_ratio,
        )
        n_queries = int(info.get('n_queries', 0))
        vote_ratio = float(info.get('vote_ratio', 0.0))
        if user_id is None:
            self.get_logger().info(
                f'[GalleryRescue] people_id={pid} face_id={fid} reject '
                f'(best_score={info.get("best_score", 0):.3f}, '
                f'vote_ratio={vote_ratio:.1%} need>={min_vote_ratio:.0%}, '
                f'votes={info.get("votes", {})}, n={n_queries})'
            )
            return 'unknown'

        self.get_logger().info(
            f'[GalleryRescue] people_id={pid} face_id={fid} -> {user_id} '
            f'votes={info.get("vote_count", 0)}/{n_queries} '
            f'({vote_ratio:.1%} >= {min_vote_ratio:.0%}) '
            f'best_score={info.get("best_score", 0):.3f} '
            f'votes={info.get("votes", {})}'
        )
        return user_id

    @staticmethod
    def is_frontal_feature_entry(entry: dict) -> bool:
        """all_features エントリが正面登録可能か判定する.

        pose 欠損や閾値超えは False。横顔の新規登録・辞書混入を防ぐ。
        """
        if not entry.get('pose_valid', False):
            return False
        yaw = float(entry.get('yaw', 0.0))
        pitch = float(entry.get('pitch', 0.0))
        roll = float(entry.get('roll', 0.0))
        return FaceAnalyzer.is_frontal(
            yaw,
            pitch,
            roll,
            yaw_threshold=FRONTAL_YAW_THRESHOLD,
            pitch_threshold=FRONTAL_PITCH_THRESHOLD,
            roll_threshold=FRONTAL_ROLL_THRESHOLD,
        )

    def add_features_to_unlabeled_pool(
        self,
        features_num: list,
        people_id: str = '',
        face_id: str = '',
    ) -> int:
        """unknown 特徴を未ラベル池へ追加する（即 new user しない）."""
        added = 0
        skipped_profile = 0
        now = time.time()
        for num in features_num:
            if num not in self.all_features:
                continue
            if num in self.unlabeled_pool:
                continue
            entry = self.all_features[num]
            # 横顔・pose 欠損は新規登録候補にしない
            if not self.is_frontal_feature_entry(entry):
                self.get_logger().info(
                    f'[UnlabeledPool] skip non-frontal: feature_num={num} '
                    f'yaw={entry.get("yaw", "?")} '
                    f'pitch={entry.get("pitch", "?")} '
                    f'roll={entry.get("roll", "?")} '
                    f'pose_valid={entry.get("pose_valid", False)}'
                )
                self.release_pending_feature(num)
                skipped_profile += 1
                continue
            # 既に辞書へ保存済みの完全一致特徴は池に入れない
            feature = entry['feature']
            if self.is_feature_duplicate(feature):
                self.release_pending_feature(num)
                continue
            self.unlabeled_pool[num] = {
                'people_id': people_id,
                'face_id': face_id,
                'added_at': now,
            }
            added += 1

        # 上限超過時は古い順に破棄
        overflow = len(self.unlabeled_pool) - MAX_UNLABELED_POOL_SIZE
        if overflow > 0:
            oldest = sorted(
                self.unlabeled_pool.items(),
                key=lambda item: item[1].get('added_at', 0.0),
            )[:overflow]
            for num, _meta in oldest:
                self.unlabeled_pool.pop(num, None)
                self.release_pending_feature(num)
            self.get_logger().warn(
                f'[UnlabeledPool] dropped {overflow} oldest feature(s) '
                f'(limit={MAX_UNLABELED_POOL_SIZE})'
            )

        if skipped_profile:
            self.get_logger().info(
                f'[UnlabeledPool] skipped {skipped_profile} non-frontal '
                f'feature(s) (people_id={people_id or "?"})'
            )
        if added:
            self.get_logger().info(
                f'[UnlabeledPool] added={added} pool_size={len(self.unlabeled_pool)} '
                f'(people_id={people_id or "?"}, face_id={face_id or "?"})'
            )
        return added

    def process_unlabeled_pool_dbscan(self) -> int:
        """未ラベル池を DBSCAN し、密集クラスタだけを既存マージ or new user する.

        既存マージはクラスタ全体の kNN（票が半数以上）のみ。重心照合は使わない。

        Returns:
            今回保存した特徴数の合計。
        """
        # 実体が消えたエントリを掃除
        stale = [num for num in self.unlabeled_pool if num not in self.all_features]
        for num in stale:
            self.unlabeled_pool.pop(num, None)

        pool_nums = sorted(self.unlabeled_pool.keys())
        min_samples = max(DBSCAN_MIN_SAMPLES, MIN_FEATURES_FOR_NEW_USER)
        if len(pool_nums) < min_samples:
            return 0

        features_list = [self.all_features[num]['feature'] for num in pool_nums]
        features = np.stack(features_list)
        eps = 1.0 - COSINE_THRESHOLD
        labels = dbscan_cluster_features(
            features,
            eps=eps,
            min_samples=min_samples,
        )
        clusters = select_dense_clusters(labels)
        noise_count = int(np.sum(labels < 0))
        self.get_logger().info(
            f'[DBSCAN] pool={len(pool_nums)} clusters={len(clusters)} '
            f'noise={noise_count} eps={eps:g} min_samples={min_samples}'
        )
        if not clusters:
            return 0

        scheduled_saves = 0
        for label, member_idx in clusters:
            member_nums = [pool_nums[i] for i in member_idx.tolist()]
            member_feats = features[member_idx]
            people_ids = sorted({
                self.unlabeled_pool[n].get('people_id', '')
                for n in member_nums
                if n in self.unlabeled_pool
            })
            face_ids = sorted({
                self.unlabeled_pool[n].get('face_id', '')
                for n in member_nums
                if n in self.unlabeled_pool
            })
            people_id = people_ids[0] if len(people_ids) == 1 else ','.join(people_ids)
            face_id = face_ids[0] if len(face_ids) == 1 else ','.join(face_ids)

            # クラスタ全体の kNN（半数以上）だけで既存マージする。重心照合はしない。
            merge_user, knn_info = find_gallery_user_by_knn(
                member_feats,
                self.dictionary,
                threshold=COSINE_THRESHOLD,
                k=GALLERY_KNN_K,
                min_vote_ratio=GALLERY_RESCUE_MIN_VOTE_RATIO,
            )
            is_existing_merge = False
            route = ''

            if merge_user is not None:
                is_existing_merge = True
                route = (
                    'unlabeled_pool(DBSCAN -> gallery merge) -> '
                    'save_features_for_user'
                )
                self.get_logger().info(
                    f'[DBSCAN] cluster={label} n={len(member_nums)} '
                    f'-> merge {merge_user} (best_score={knn_info.get("best_score", 0):.3f})'
                )
            else:
                existing_user = self.find_existing_user_for_features(member_feats)
                if existing_user:
                    merge_user = existing_user
                    is_existing_merge = True
                    route = (
                        'unlabeled_pool(DBSCAN -> hash merge) -> '
                        'save_features_for_user'
                    )
                    self.get_logger().info(
                        f'[DBSCAN] cluster={label} n={len(member_nums)} '
                        f'-> hash merge {merge_user}'
                    )
                else:
                    merge_user = self.generate_new_user_name(self.dictionary)
                    route = (
                        'unlabeled_pool(DBSCAN -> new_user) -> '
                        'save_features_for_user'
                    )
                    self.get_logger().info(
                        f'[DBSCAN] cluster={label} n={len(member_nums)} '
                        f'-> new user {merge_user}'
                    )
                    print(f'New user detected: {merge_user}')

            if not merge_user:
                continue

            should_confirm = bool(is_existing_merge or merge_user)
            if should_confirm and people_ids and len(people_ids) == 1 and people_ids[0]:
                self.update_dictionary(people_ids[0], merge_user)

            self._enqueue_save_features_job(
                _SaveFeaturesJob(
                    user_name=merge_user,
                    features_num=list(member_nums),
                    route=route,
                    source='unlabeled_pool_dbscan',
                    people_id=people_id,
                    face_id=face_id,
                )
            )
            scheduled_saves += 1

            for num in member_nums:
                self.unlabeled_pool.pop(num, None)

        if scheduled_saves:
            self.get_logger().info(
                f'[DBSCAN] scheduled_saves={scheduled_saves} '
                f'remaining_pool={len(self.unlabeled_pool)}'
            )
        return scheduled_saves

    def callback(self, color_img_src: CompressedImage):
        self.frame_count_up()

        color_img: np.ndarray = self.bridge.compressed_imgmsg_to_cv2(color_img_src)
        cap_height, cap_width = color_img.shape[:2]

        # 検出実施 #############################################################
        detected_faces = self.face_analyzer.detect_faces(color_img)

        # Create header with timestamp
        header = Header()
        header.stamp = self.get_clock().now().to_msg()  # Current time
        header.frame_id = "room_camera1"  # Frame ID        
        
        self.recognition_results = FaceRecognitionResult()
        self.recognition_results.header = header

        for detected_face in detected_faces:

            # 顔の四角形の位置を取得
            x, y, w, h = detected_face.bbox

            # 顔の座標が画像範囲外にある場合、スキップ
            if x < 20 or y < 20 or x + w > cap_width -20 or y + h > cap_height -20:
                continue  # 画面外の顔を無視

            # 検出信頼度が低い顔は照合・辞書蓄積の対象外（param min_det_score で調整可）
            if detected_face.det_score < self.min_det_score:
                continue

            face_info = FaceInfo()
            face_info.id, face_info.score, face_info.box, face_info.embedding = self.identify_face(detected_face, color_img)
            face_info.feature_num = self.feature_num
            self.recognition_results.faces.append(face_info)
            self.feature_num = self.feature_num + 1

        self.publisher.publish(self.recognition_results)

        # 数秒ごとに辞書更新 + 未ラベル池の DBSCAN 登録判定（バックグラウンド）
        if time.time() - self.last_renew_time > 2:
            history_snapshot = self.last_recognition_history
            self.last_recognition_history = None
            self._schedule_dictionary_renew(history_snapshot)
            self.last_renew_time = time.time()

    def callback_recognition_history(self, msg: RecognitionHistory):
        # recognition_history を受け取るが、辞書更新時まで保持しておく
        self.last_recognition_history = msg  # 最後に受信したデータを保存
    
    def identify_face(self, detected_face: DetectedFace, image):
        embedding = detected_face.embedding.copy()
        box = [int(v) for v in detected_face.bbox]
        is_frontal = detected_face.is_frontal

        if is_frontal:
            user_id, score = self.matching(embedding, self.dictionary, COSINE_THRESHOLD)
            face_id = user_id

            # 特徴とfeature_numをall_featuresに追加（角度は保存時に再検証する）
            self.all_features[self.feature_num] = {
                "feature": embedding,
                "user_id": user_id,
                "score": score,
                "yaw": float(detected_face.yaw),
                "pitch": float(detected_face.pitch),
                "roll": float(detected_face.roll),
                "pose_valid": bool(detected_face.pose_valid),
            }

            x, y, w, h = detected_face.bbox
            self.all_images[self.feature_num] = image[y:y + h, x:x + w].copy()
        else:
            user_id, score = self.matching(embedding, self.profile_dictionary, PROFILE_COSINE_THRESHOLD)
            face_id = f"{user_id}@profile" if user_id != "unknown" else "unknown@profile"

        # 描画/PCAプロット用に特徴を配信する（正面・非正面を問わず全ての検出顔）。
        # unlabeled プロットのリアルタイム表示は feature_info を元にするため、
        # 非正面(@profile)顔でも配信して現フレームの点を出せるようにする。
        feat_msg = FeatureInfo()
        feat_msg.feature_num = int(self.feature_num)
        feat_msg.feature = embedding.astype(np.float32).tolist()
        self.feature_pub.publish(feat_msg)

        return face_id, score, box, embedding.astype(np.float32).tolist()

    @staticmethod
    def max_disk_feature_index(user_dir: str, user_name: str) -> int:
        """ディスク上の正面特徴ファイルから最大連番を返す（無ければ0）."""
        prefix = f'{user_name}_'
        max_idx = 0
        for path in glob.glob(os.path.join(user_dir, f'{prefix}*.npy')):
            stem = os.path.splitext(os.path.basename(path))[0]
            suffix = stem[len(prefix):]
            if suffix.isdigit():
                max_idx = max(max_idx, int(suffix))
        return max_idx

    def compute_feature_hash(self, feature) -> str:
        """正規化済み特徴ベクトルの内容ハッシュを返す。"""
        vec = np.asarray(feature, dtype=np.float32).reshape(-1).copy()
        faiss.normalize_L2(vec.reshape(1, -1))
        return hashlib.md5(vec.tobytes()).hexdigest()

    def compute_image_hash(self, image) -> str:
        """顔画像(JPG相当)の内容ハッシュを返す。"""
        if isinstance(image, np.ndarray):
            arr = np.ascontiguousarray(image)
        else:
            arr = np.ascontiguousarray(np.array(image))
        return hashlib.md5(arr.tobytes()).hexdigest()

    def rebuild_saved_feature_hashes(self) -> None:
        """辞書内の全正面特徴から保存済み特徴ハッシュ集合を再構築する。"""
        self.saved_feature_hashes = set()
        for features in self.dictionary.values():
            for feature in features:
                self.saved_feature_hashes.add(self.compute_feature_hash(feature))

    def rebuild_saved_image_hashes(self) -> None:
        """ディスク上の正面顔JPGから保存済み画像ハッシュ集合を再構築する。"""
        self.saved_image_hashes = set()
        for user_dir in glob.glob(os.path.join(DIRECTORY, 'user_*')):
            for image_path in glob.glob(os.path.join(user_dir, '*.jpg')):
                image = cv2.imread(image_path)
                if image is None:
                    continue
                self.saved_image_hashes.add(self.compute_image_hash(image))

    def rebuild_saved_hashes(self) -> None:
        """保存済み特徴・画像ハッシュ集合を辞書/ディスクから再構築する。"""
        self.rebuild_saved_feature_hashes()
        self.rebuild_saved_image_hashes()

    def is_feature_duplicate(self, feature) -> bool:
        """特徴ハッシュが既存辞書と一致するか判定する。"""
        return self.compute_feature_hash(feature) in self.saved_feature_hashes

    def is_image_duplicate(self, image) -> bool:
        """画像内容ハッシュが既に保存済みか判定する。"""
        return self.compute_image_hash(image) in self.saved_image_hashes

    def find_user_for_feature_hash(self, feature_hash: str) -> str | None:
        """特徴ハッシュに一致する既存ユーザーを返す。無ければ None。"""
        for user_id, features in self.dictionary.items():
            for feature in features:
                if self.compute_feature_hash(feature) == feature_hash:
                    return user_id
        return None

    def find_existing_user_for_features(self, features: np.ndarray) -> str | None:
        """保存候補特徴群のうち、ハッシュ一致する特徴があればその user_id を返す。"""
        if not self.dictionary:
            return None
        votes: Counter = Counter()
        for feature in features:
            feature_hash = self.compute_feature_hash(feature)
            if feature_hash not in self.saved_feature_hashes:
                continue
            user_id = self.find_user_for_feature_hash(feature_hash)
            if user_id is not None:
                votes[user_id] += 1
        if not votes:
            return None
        return votes.most_common(1)[0][0]

    def release_pending_feature(self, num: int) -> None:
        """all_features / all_images から未保存の feature_num を破棄する。"""
        self.all_features.pop(num, None)
        self.all_images.pop(num, None)

    def register_saved_hashes(self, feature, image=None) -> None:
        """保存した特徴・画像のハッシュを集合へ登録する。"""
        self.saved_feature_hashes.add(self.compute_feature_hash(feature))
        if image is not None:
            self.saved_image_hashes.add(self.compute_image_hash(image))

    def count_user_features(self, user_name: str) -> int:
        """ユーザーの正面特徴数を返す（メモリとディスクの大きい方）."""
        mem_count = len(self.dictionary.get(user_name, []))
        if not self.save_registration:
            return mem_count
        user_dir = os.path.join(DIRECTORY, user_name)
        if not os.path.isdir(user_dir):
            return mem_count
        disk_count = len(glob.glob(os.path.join(user_dir, f'{user_name}_*.npy')))
        return max(mem_count, disk_count)

    def append_registration_memo(
        self,
        *,
        user_name: str,
        route: str,
        source: str,
        people_id: str,
        face_id: str,
        requested_feature_nums: list,
        saved_items: list,
        skipped_feature_nums: list,
    ) -> None:
        """登録履歴を jsonl へ追記する。route には通過関数の経路を入れる。"""
        memo = {
            'timestamp': datetime.now().isoformat(timespec='seconds'),
            'user_name': user_name,
            'route': route,
            'source': source,
            'people_id': people_id,
            'face_id': face_id,
            'requested_feature_nums': requested_feature_nums,
            'saved_feature_nums': [item['feature_num'] for item in saved_items],
            'skipped_feature_nums': skipped_feature_nums,
            'saved_count': len(saved_items),
            'items': saved_items,
        }
        os.makedirs(os.path.dirname(REGISTRATION_MEMO_PATH), exist_ok=True)
        with open(REGISTRATION_MEMO_PATH, 'a', encoding='utf-8') as memo_file:
            memo_file.write(json.dumps(memo, ensure_ascii=False) + '\n')

    def append_rank_order_merge_memo(
        self,
        *,
        trigger_user: str,
        plans: list,
        executed_merges: list,
        decision: str = 'executed',
        request_id: Optional[str] = None,
        proposals: Optional[list] = None,
    ) -> None:
        """rank-order マージ履歴を jsonl へ追記する (定時 push でバックアップ)."""
        memo = {
            'timestamp': datetime.now().isoformat(timespec='seconds'),
            'trigger_user': trigger_user,
            'algorithm': 'rank_order_Dm',
            'rank_order_k': RANK_ORDER_K,
            'rank_order_dm_threshold': RANK_ORDER_DM_THRESHOLD,
            'decision': decision,
            'planned_merges': [
                {'source_user': source, 'target_user': target}
                for source, target in plans
            ],
            'executed_merges': executed_merges,
        }
        if request_id:
            memo['request_id'] = request_id
        if proposals:
            memo['proposals'] = proposals
        os.makedirs(os.path.dirname(RANK_ORDER_MERGE_MEMO_PATH), exist_ok=True)
        with open(RANK_ORDER_MERGE_MEMO_PATH, 'a', encoding='utf-8') as memo_file:
            memo_file.write(json.dumps(memo, ensure_ascii=False) + '\n')

    def save_features_for_user(
        self,
        user_name: str,
        features_num: list,
        route: str = 'unknown -> save_features_for_user',
        source: str = 'unknown',
        people_id: str = '',
        face_id: str = '',
    ) -> int:
        """Persist feature_num list to dictionary memory and optionally disk.

        1ユーザーあたり MAX_FEATURES_PER_USER 件を超える正面特徴・画像は追加しない。
        既存辞書と重複する特徴/画像はスキップする。
        pose 欠損・横顔（yaw/pitch/roll しきい値外）は保存しない。
        """
        with self._dict_lock:
            # 辞書にユーザーを登録
            if user_name not in self.dictionary:
                self.dictionary[user_name] = []
            self._ensure_profile_user_entry(user_name)
            current_count = self.count_user_features(user_name)
        remaining = MAX_FEATURES_PER_USER - current_count
        if remaining <= 0:
            self.get_logger().info(
                f'[dict_renew] skip save: {user_name} already has '
                f'{current_count} feature(s) (limit={MAX_FEATURES_PER_USER})'
            )
            return 0

        user_dir = None
        disk_idx = 1
        if self.save_registration:
            # 新しいディレクトリを作成
            user_dir = os.path.join(DIRECTORY, user_name)
            os.makedirs(user_dir, exist_ok=True)
            # 再起動後も既存ファイルの最大連番の続きから保存する
            # （セッション内 feature_num をファイル名に使うと小さい番号で上書きされるため）
            disk_idx = self.max_disk_feature_index(user_dir, user_name) + 1

        saved = 0
        skipped = 0
        skipped_profile = 0
        saved_items = []
        skipped_feature_nums = []
        # 特徴ベクトルを保存（上限まで）
        for num in features_num:
            if saved >= remaining:
                break
            if num not in self.all_features:
                continue
            entry = self.all_features[num]
            # 横顔・pose 欠損は正面辞書へ保存しない
            if not self.is_frontal_feature_entry(entry):
                self.get_logger().info(
                    f'[dict_renew] skip non-frontal: feature_num={num} '
                    f'yaw={entry.get("yaw", "?")} '
                    f'pitch={entry.get("pitch", "?")} '
                    f'roll={entry.get("roll", "?")} '
                    f'pose_valid={entry.get("pose_valid", False)}'
                )
                self.release_pending_feature(num)
                skipped_profile += 1
                skipped_feature_nums.append(num)
                continue
            feature = entry["feature"]
            image = self.all_images.get(num)

            if self.is_feature_duplicate(feature):
                self.get_logger().info(
                    f'[dict_renew] skip duplicate feature: feature_num={num}'
                )
                self.release_pending_feature(num)
                skipped += 1
                skipped_feature_nums.append(num)
                continue
            if image is not None and self.is_image_duplicate(image):
                self.get_logger().info(
                    f'[dict_renew] skip duplicate image: feature_num={num}'
                )
                self.release_pending_feature(num)
                skipped += 1
                skipped_feature_nums.append(num)
                continue

            with self._dict_lock:
                self.dictionary[user_name].append(feature)
            feature_hash = self.compute_feature_hash(feature)
            image_hash = self.compute_image_hash(image) if image is not None else None
            feature_path = None
            image_path = None
            if self.save_registration and user_dir is not None:
                # 保存処理（ディスク連番はユーザー単位で単調増加）
                feature_path = os.path.join(user_dir, f"{user_name}_{disk_idx}.npy")
                np.save(feature_path, feature)
                if image is not None:
                    # 顔画像保存
                    image_path = os.path.join(user_dir, f"{user_name}_{disk_idx}.jpg")
                    if isinstance(image, np.ndarray):
                        image_to_save = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                        Image.fromarray(image_to_save).save(image_path, format="JPEG")
                    else:
                        image.save(image_path, format="JPEG")
                disk_idx += 1
            saved_items.append({
                'feature_num': num,
                'feature_path': feature_path,
                'image_path': image_path,
                'feature_hash': feature_hash,
                'image_hash': image_hash,
            })
            self.register_saved_hashes(feature, image)
            self.release_pending_feature(num)
            saved += 1
        if skipped:
            self.get_logger().info(
                f'[dict_renew] skipped {skipped} duplicate feature(s) for {user_name}'
            )
        if skipped_profile:
            self.get_logger().info(
                f'[dict_renew] skipped {skipped_profile} non-frontal '
                f'feature(s) for {user_name}'
            )
        if saved:
            print(
                f"Saved {saved} feature(s) to {user_name} "
                f"(total={len(self.dictionary[user_name])})"
            )
            self.append_registration_memo(
                user_name=user_name,
                route=route,
                source=source,
                people_id=people_id,
                face_id=face_id,
                requested_feature_nums=features_num,
                saved_items=saved_items,
                skipped_feature_nums=skipped_feature_nums,
            )
            if self.save_registration:
                # 直後のディスク同期タイマーで再読込されないよう署名を更新する
                with self._dict_lock:
                    self._disk_backed_users.add(user_name)
                    self._face_models_signature = face_models_signature(DIRECTORY)
        return saved

    @staticmethod
    def meets_existing_feature_add_gate(face) -> bool:
        """通常経路で既存ユーザーへ特徴追加する累積スコア条件.

        accumulate_score > 3 かつ 平均スコア > 0.6 のときだけ True。
        ギャラリー救済・ハッシュ一致・DBSCAN 既存マージでは使わない。
        """
        if face.total_features <= 0:
            return False
        average_score = face.accumulate_score / face.total_features
        return face.accumulate_score > 3 and average_score > 0.6

    def save_and_confirm_existing_user(
        self,
        people_id: str,
        user_name: str,
        features_num: list,
        *,
        route: str,
        face_id: str = '',
        source: str = 'dictionary_renew',
    ) -> int:
        """既存ユーザーへ保存を試し、保存条件を満たしたとして確定名を通知する.

        重複・上限で saved=0 でも青枠（/dictionary_update で名前）にする。

        Returns:
            保存件数（非同期保存のため常に 0。実保存はバックグラウンド）。
        """
        self.update_dictionary(people_id, user_name)
        if self._stall_diag:
            self.get_logger().warn(
                f'[stall_diag] dictionary_update published people_id={people_id} '
                f'name={user_name} t_mono={time.monotonic():.3f}'
            )
        self._enqueue_save_features_job(
            _SaveFeaturesJob(
                user_name=user_name,
                features_num=list(features_num),
                route=route,
                source=source,
                people_id=people_id,
                face_id=face_id,
            )
        )
        return 0

    def dictionary_renew(self, msg: RecognitionHistory):
        """recognition_history に基づき辞書を更新する.

        face_id ごとに評価し、同一 people_id 内の別 face_id とは混ぜない。
        LP が unknown のときは常にギャラリー kNN で既存救済を試みる。
        それでも unknown のバケットは即 new user せず、次の2段で扱う:

        1. ハッシュ一致なら既存へマージ
        2. 未ヒットは未ラベル池へ送り、定期 DBSCAN で密集クラスタだけ登録

        既存ユーザー確定（青枠）は、既存へ保存する条件を満たしたときに出す
        （保存件数0でも可）:

        - 通常: face_id 一致 + 累積>3 かつ平均>0.6
        - ギャラリー救済: LP=unknown → ギャラリー kNN ヒット（スコアゲートなし）
        - ハッシュ一致: 既存と同一特徴（スコアゲートなし）
        """
        print("辞書の更新を開始します")
        recognition_history = msg
        renew_t0 = time.perf_counter() if self._stall_diag else 0.0

        # 特徴数とスコアの計算（face_id バケット単位）
        for user in recognition_history.users:
            people_id = user.people_id

            for face in user.face_info:
                # 横顔は数えない
                if face.id.endswith('@profile'):
                    continue
                # 一定数の特徴がないと辞書に登録しない
                if face.total_features <= MIN_FEATURES_FOR_NEW_USER:
                    continue

                face_id = face.id
                features_num = [
                    int(fn) for fn in face.features_num
                    if int(fn) in self.all_features
                ]
                # features_num の各番号に対応する特徴が存在するかをチェック
                features_list = [
                    self.all_features[num]["feature"]
                    for num in features_num
                ]
                # features_list が空でないことを確認してから np.stack を呼び出す
                if not features_list:
                    print(
                        f"{people_id} face_id={face_id}: "
                        "all_features に該当特徴がありませんでした"
                    )
                    continue

                features = np.stack(features_list)
                lp_t0 = time.perf_counter()
                best_user = self.label_propagation(
                    features, people_id=people_id, face_id=face_id
                )
                if self._stall_diag:
                    self.get_logger().warn(
                        f'[stall_diag] LP ms={(time.perf_counter() - lp_t0) * 1000.0:.1f} '
                        f'people_id={people_id} face_id={face_id}'
                    )
                if not best_user:
                    continue

                # LP が unknown ならギャラリー救済（閾値超え票が半数以上なら既存へ）
                gallery_rescued = False
                if best_user.startswith("unknown"):
                    gallery_user = self.gallery_rescue_decide(
                        features,
                        people_id=people_id,
                        face_id=face_id,
                        threshold=COSINE_THRESHOLD,
                    )
                    if not gallery_user.startswith('unknown'):
                        best_user = gallery_user
                        gallery_rescued = True

                print(
                    f"Selected user: {best_user} "
                    f"(people_id={people_id}, face_id={face_id}, n={len(features_num)}, "
                    f"gallery_rescued={gallery_rescued})"
                )

                # ギャラリーでも unknown: face_id=unknown のみ池行き（即 new user 禁止）
                if best_user.startswith("unknown"):
                    if face_id != "unknown":
                        self.get_logger().info(
                            f'[dict_renew] skip pool: people_id={people_id} '
                            f'face_id={face_id} LP=unknown gallery=miss '
                            f'(only unknown bucket enters unlabeled pool)'
                        )
                        continue

                    existing_user = self.find_existing_user_for_features(features)
                    if existing_user:
                        # ハッシュ一致 → 既存へ保存条件満たす → 青枠
                        self.get_logger().info(
                            f'[dict_renew] duplicate bucket -> merge to {existing_user} '
                            f'(people_id={people_id}, face_id={face_id})'
                        )
                        self.save_and_confirm_existing_user(
                            people_id,
                            existing_user,
                            features_num,
                            route='dictionary_renew(unknown -> existing hash match) -> '
                                  'save_features_for_user',
                            face_id=face_id,
                        )
                        continue

                    # 未ヒットは未ラベル池へ（DBSCAN 後にのみ new user）
                    self.add_features_to_unlabeled_pool(
                        features_num, people_id=people_id, face_id=face_id
                    )
                    self.update_dictionary(people_id, "none")
                    continue

                # 既存の user の場合、face_id が LP 結果と一致するときのみ特徴を辞書に追加
                # ギャラリー救済時は face_id 不問（バケット全体を保存）
                if face_id != best_user and not gallery_rescued:
                    self.get_logger().info(
                        f'[dict_renew] skip existing-user: people_id={people_id} '
                        f'face_id={face_id} LP={best_user} (face_id must match)'
                    )
                    continue

                # ギャラリー救済: バケット全特徴を保存＋青枠
                if gallery_rescued:
                    self.save_and_confirm_existing_user(
                        people_id,
                        best_user,
                        features_num,
                        route='dictionary_renew(gallery_rescued) -> '
                              'save_features_for_user',
                        face_id=face_id,
                    )
                    continue

                # 通常の既存追加: 累積>3 かつ 平均>0.6 が保存条件 → 満たせば青枠
                average_score = face.accumulate_score / face.total_features
                print("average_score: ", average_score)
                if not self.meets_existing_feature_add_gate(face):
                    self.get_logger().info(
                        f'[dict_renew] existing gate fail -> no confirm '
                        f'(people_id={people_id}, face_id={face_id}, '
                        f'user={best_user}, accumulate={face.accumulate_score:.3f}, '
                        f'avg={average_score:.3f})'
                    )
                    self.update_dictionary(people_id, "none")
                    continue

                self.save_and_confirm_existing_user(
                    people_id,
                    best_user,
                    features_num,
                    route='dictionary_renew(existing_user) -> save_features_for_user',
                    face_id=face_id,
                )

        if self._stall_diag:
            self.get_logger().warn(
                f'[stall_diag] dictionary_renew_done ms='
                f'{(time.perf_counter() - renew_t0) * 1000.0:.1f}'
            )

    def label_propagation(
        self, unlabeled_features, people_id: str = '', face_id: str = ''
    ) -> str:
        labeled_features = []    # 全ラベル付き特徴量
        labeled_labels = []      # ラベル(数値)

        # ---------- 1) ラベル付きデータの読み込み ----------
        # self.dictionary からユーザーIDと特徴を抽出
        user_ids = sorted(self.dictionary.keys())  # すべてのユーザーIDを取得
        # ユーザーIDから数値ラベルへのマッピングを作る
        # 例: user_yoki -> 0, user_john -> 1, ...
        user_id_to_label = {uid: idx for idx, uid in enumerate(sorted(user_ids))}
        # あとで表示時に数字→名前へ戻すマップ
        label_to_user_id = {v: k for k, v in user_id_to_label.items()}
        # 実際の特徴量とラベルを集める
        for user_id in user_ids:
            label_value = user_id_to_label[user_id]
            features = self.dictionary[user_id]
            for feature in features:
                labeled_features.append(feature)  # 各ユーザーの特徴ベクトルを追加
                labeled_labels.append(label_value)  # ラベルを追加

        # 辞書が空のときは LabelPropagation せず新規ユーザー扱いにする
        if not labeled_features:
            self.get_logger().warn(
                f'[LP] people_id={people_id} face_id={face_id} '
                f'dictionary empty -> unknown (new user)'
            )
            return "unknown"

        # ---------- 3) LabelPropagation 用のデータ準備 ----------
        #  labeled_features + unlabeled_features を連結し、ラベル配列を作る
        labeled_features = np.vstack(labeled_features).astype(np.float32)
        all_features = np.vstack([labeled_features, unlabeled_features])
        num_labeled = len(labeled_features)
        num_unlabeled = len(unlabeled_features)
        # 既知ラベル: labeled_labels, 未知ラベル: -1
        all_labels = np.array(labeled_labels + [-1]*num_unlabeled, dtype=int)

        # ---------- 4) LabelPropagation の実行 ----------
        # n_neighbors はサンプル数を超えられない（超えると sklearn が ValueError）。
        # 辞書が小さいうちでも落ちないよう、サンプル数-1 で上限クリップする。
        n_samples = len(all_features)
        n_neighbors = max(1, min(100, n_samples - 1))
        label_prop = LabelPropagation(kernel='knn', n_neighbors=n_neighbors)
        label_prop.fit(all_features, all_labels)
        final_labels = label_prop.transduction_
        # label_distributions_ (各サンプルが各クラスに属する確率分布)
        label_probs = label_prop.label_distributions_

        # ---------- 5) 「確信度が低い」サンプルを新規クラスに再割り当て ----------
        threshold = LP_CONFIDENCE_THRESHOLD
        existing_max_label = final_labels.max()  # 既存の最大ラベルID
        new_label_id = existing_max_label + 1    # 新規クラスのラベルID
        unlabeled_max_probs: list[float] = []
        low_confidence_count = 0
        for i, probs in enumerate(label_probs):
            if all_labels[i] == -1:  # もともと未ラベル
                max_prob = float(np.max(probs))
                unlabeled_max_probs.append(max_prob)
                if max_prob < threshold:
                    low_confidence_count += 1
                    final_labels[i] = new_label_id

        # 伝播後のラベルをカウントして最も多いラベルを決定
        # ここで最も頻繁に現れるラベルを返します
        label_counts = Counter(final_labels[num_labeled:])  # ラベルなしデータに対応する部分
        most_common_label, most_common_count = label_counts.most_common(1)[0]  # 最も頻繁に現れるラベルとその数

        # 辞書から指定したキー（ここでは most_common_label）に対応する値を取得します。
        # もしそのキーが辞書に存在しない場合、2番目の引数（ここでは "unknown"）を返します。
        most_common_user_id = label_to_user_id.get(most_common_label, "unknown")

        self.log_label_propagation_confidence(
            people_id=people_id,
            face_id=face_id,
            threshold=threshold,
            num_labeled=num_labeled,
            unlabeled_max_probs=unlabeled_max_probs,
            low_confidence_count=low_confidence_count,
            new_label_id=new_label_id,
            label_counts=label_counts,
            label_to_user_id=label_to_user_id,
            most_common_label=most_common_label,
            most_common_count=most_common_count,
            most_common_user_id=most_common_user_id,
        )
        return most_common_user_id

    def log_label_propagation_confidence(
        self,
        *,
        people_id: str,
        face_id: str,
        threshold: float,
        num_labeled: int,
        unlabeled_max_probs: list,
        low_confidence_count: int,
        new_label_id: int,
        label_counts: Counter,
        label_to_user_id: dict,
        most_common_label: int,
        most_common_count: int,
        most_common_user_id: str,
    ) -> None:
        pid = people_id or '?'
        fid = face_id or '?'
        n = len(unlabeled_max_probs)
        if n == 0:
            self.get_logger().info(f'[LP] people_id={pid} face_id={fid} no unlabeled samples')
            return

        arr = np.asarray(unlabeled_max_probs, dtype=np.float32)
        self.get_logger().info(
            f'[LP] people_id={pid} face_id={fid} threshold={threshold:g} '
            f'unlabeled={n} dictionary_refs={num_labeled} '
            f'max_prob min={arr.min():.3f} mean={arr.mean():.3f} max={arr.max():.3f} '
            f'below_threshold={low_confidence_count}/{n} '
            f'-> result={most_common_user_id} '
            f'(votes={most_common_count}/{n}, label_id={most_common_label})'
        )

        # 確信度ヒストグラム（0.1 刻み）
        buckets = {f'{lo:.1f}-{hi:.1f}': 0 for lo, hi in zip(np.arange(0, 1, 0.1), np.arange(0.1, 1.1, 0.1))}
        for p in unlabeled_max_probs:
            idx = min(int(p * 10), 9)
            lo = idx / 10
            hi = lo + 0.1
            buckets[f'{lo:.1f}-{hi:.1f}'] += 1
        hist = ' '.join(f'{k}:{v}' for k, v in buckets.items() if v > 0)
        self.get_logger().info(f'[LP] people_id={pid} face_id={fid} max_prob histogram: {hist}')

        # 投票内訳（上位5）
        vote_parts = []
        for label_id, count in label_counts.most_common(5):
            uid = label_to_user_id.get(label_id, f'new_label_{label_id}')
            vote_parts.append(f'{uid}={count}')
        self.get_logger().info(f'[LP] people_id={pid} face_id={fid} label votes: {", ".join(vote_parts)}')

        if low_confidence_count > 0:
            self.get_logger().info(
                f'[LP] people_id={pid} face_id={fid} {low_confidence_count} sample(s) '
                f'max_prob<{threshold:g} -> reassigned to new_label_id={new_label_id} (maps to unknown)'
            )

    def update_dictionary(self, people_id: str, user_name: str):
        # user_name が文字列か確認
        if not isinstance(user_name, str):
            print(f"Invalid user_name type: {type(user_name)}. Expected 'str'.")
            return
        
        if user_name == "none":
            print("新しいユーザーは登録されませんでした")
            
        # Create header with timestamp
        header = Header()
        header.stamp = self.get_clock().now().to_msg()  # Current time
        header.frame_id = "room_camera1"  # Frame ID

        update_msg = DictionaryUpdate()
        update_msg.header = header
        update_msg.people_id = people_id
        update_msg.name = user_name
        self.update_pub.publish(update_msg)

def main(args=None):
    rclpy.init(args=args)

    people_recognition_node = PeopleRecognitionNode()

    try:
        rclpy.spin(people_recognition_node)

    except KeyboardInterrupt:
        pass

    finally:
        # 終了処理
        people_recognition_node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
