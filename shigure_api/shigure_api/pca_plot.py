"""PCA feature-map state for /ws/pca_plot WebSocket clients."""

from __future__ import annotations

import asyncio
import pickle
import queue
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Set, Tuple

from pydantic import BaseModel

from shigure_api.config import PRESENCE_TIMEOUT_SEC
from shigure_core.util.face_models_dir import (
    ConfirmationKind,
    NewUserSkeletonPhaseTracker,
    RegistrationPhase,
    auto_numbered_slot_from_user_id,
    numbered_slots_from_face_models_dir,
)
from shigure_api.feature_images import feature_num_from_stem

Point2D = Tuple[float, float]


class PcaPlotPoint(BaseModel):
    x: float
    y: float
    feature_num: int


class PreConfirmTrajectory(BaseModel):
    people_id: str
    face_id: Literal['unknown'] = 'unknown'
    points: List[Tuple[float, float]]


class PcaPlotState(BaseModel):
    type: Literal['pca_plot_state'] = 'pca_plot_state'
    timestamp: str
    sequence: int
    dictionary: Dict[str, List[PcaPlotPoint]]
    labeled_new: Dict[str, List[PcaPlotPoint]]
    unlabeled: List[PcaPlotPoint]
    trajectories_pre_confirm: List[PreConfirmTrajectory]
    # 連番 user_id のみ。初回骨格確定セッション vs 別骨格での再確定。
    registration_phases: Dict[str, RegistrationPhase] = {}
    # 在室中ユーザーの確定種別（連番: new/existing、名前付き: named_existing）。
    confirmation_kinds: Dict[str, ConfirmationKind] = {}


class PcaUnlabeledUpdate(BaseModel):
    type: Literal['pca_unlabeled_update'] = 'pca_unlabeled_update'
    timestamp: str
    sequence: int
    unlabeled: List[PcaPlotPoint]


class PcaTrajectoryUpdate(BaseModel):
    type: Literal['pca_trajectory_update'] = 'pca_trajectory_update'
    timestamp: str
    trajectories_pre_confirm: List[PreConfirmTrajectory]


class PcaSegmentClosed(BaseModel):
    type: Literal['pca_segment_closed'] = 'pca_segment_closed'
    timestamp: str
    people_id: str
    user_id: str
    promoted_feature_nums: List[int]
    registration_phase: Optional[RegistrationPhase] = None
    confirmation_kind: Optional[ConfirmationKind] = None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class PcaTransformer:
    """512-dim embedding -> 2D using pca_model.pkl (same rules as feature_plot node)."""

    def __init__(self, pca_path: Path) -> None:
        self._pca_path = pca_path
        self._pca = None
        self._expected_dim: Optional[int] = None
        self.reload(pca_path)

    def reload(self, pca_path: Optional[Path] = None) -> None:
        path = pca_path or self._pca_path
        self._pca_path = path
        self._pca = None
        self._expected_dim = None
        if path.is_file():
            with open(path, 'rb') as f:
                self._pca = pickle.load(f)
            self._expected_dim = getattr(self._pca, 'n_features_in_', None)

    def transform(self, feature: List[float]) -> Optional[Point2D]:
        import numpy as np

        feat = np.asarray(feature, dtype=np.float32).reshape(1, -1)
        try:
            if self._pca is not None and (
                self._expected_dim is None or feat.shape[1] == self._expected_dim
            ):
                pt = self._pca.transform(feat)[0]
            else:
                import faiss

                faiss.normalize_L2(feat)
                pt = feat[0, :2]
            return float(pt[0]), float(pt[1])
        except Exception:
            return None


def load_dictionary_points(
    face_models_dir: Path, transformer: PcaTransformer
) -> Dict[str, List[PcaPlotPoint]]:
    out: Dict[str, List[PcaPlotPoint]] = {}
    if not face_models_dir.is_dir():
        return out
    for user_dir in sorted(face_models_dir.glob('user_*')):
        if not user_dir.is_dir():
            continue
        uid = user_dir.name
        points: List[PcaPlotPoint] = []
        for npy_path in sorted(user_dir.glob('*.npy')):
            import numpy as np

            fn = feature_num_from_stem(uid, npy_path.stem)
            if fn is None:
                continue
            raw = np.squeeze(np.load(npy_path)).astype(np.float32).reshape(-1).tolist()
            pt = transformer.transform(raw)
            if pt is not None:
                points.append(PcaPlotPoint(x=pt[0], y=pt[1], feature_num=fn))
        if points:
            out[uid] = points
    return out


def should_promote_face_for_user(face_id: str, confirmed_user_id: str) -> bool:
    """確定時に色付け対象とする face_id バケットか判定する.

    - 確定名と一致するバケット
    - unknown バケット（新規 user_new* および Faiss/LP で既存ユーザーへ救済された場合）
    横顔(@profile)は対象外。
    """
    if face_id.endswith('@profile'):
        return False
    if face_id == confirmed_user_id:
        return True
    # LP/Faiss 救済では history 上の face_id が unknown のまま既存 user_* へ確定することがある。
    if face_id == 'unknown':
        return True
    return False


class PcaPlotStateBuilder:
    """Thread-safe PCA plot state (mirrors feature_plot logic, pre_confirm trajectories only)."""

    def __init__(
        self,
        face_models_dir: Path,
        pca_path: Path,
        *,
        redraw_every: int = 1,
        trajectory_max_points: int = 50,
        presence_timeout: float = PRESENCE_TIMEOUT_SEC,
        show_full_dictionary: bool = False,
    ) -> None:
        self._lock = threading.Lock()
        self._redraw_every = max(1, redraw_every)
        self._trajectory_max_points = max(2, trajectory_max_points)
        # 今映っているユーザーのみプロットするための在室追跡（user_id -> 最終認識時刻）。
        self._presence_timeout = max(0.0, presence_timeout)
        # true のとき eliminate-low-quality-images 相当で辞書全特徴を API 配信する。
        self._show_full_dictionary = bool(show_full_dictionary)
        self._present_last_seen: Dict[str, float] = {}
        # 未確定ユーザー（people_id 単位）の在室追跡と、その people が持つ unlabeled 特徴番号。
        self._present_people_last_seen: Dict[str, float] = {}
        self._people_feature_nums: Dict[str, Set[int]] = {}
        self._sequence = 0
        self._feature_counter = 0
        self._face_models_dir = face_models_dir
        self._pca_path = pca_path

        self._transformer = PcaTransformer(pca_path)
        self._dictionary: Dict[str, List[PcaPlotPoint]] = load_dictionary_points(
            face_models_dir, self._transformer
        )
        self._labeled_new: Dict[str, List[PcaPlotPoint]] = defaultdict(list)
        self._unlabeled: Dict[int, Point2D] = {}
        self._feature_map: Dict[int, Point2D] = {}
        self._raw_features: Dict[int, List[float]] = {}
        self._confirmed_people: Dict[str, str] = {}
        self._registration_phase_tracker = NewUserSkeletonPhaseTracker(
            numbered_slots_on_disk=numbered_slots_from_face_models_dir(
                face_models_dir
            ),
        )
        self._promoted_feature_nums: Set[int] = set()
        self._latest_history = None
        self._known_user_count = sum(
            1 for p in face_models_dir.glob('user_*') if p.is_dir()
        ) if face_models_dir.is_dir() else 0

    def on_feature_info(self, feature_num: int, feature: List[float]) -> bool:
        """Returns True if clients should receive an update (redraw_every)."""
        pt = self._transformer.transform(feature)
        if pt is None:
            return False
        with self._lock:
            self._raw_features[feature_num] = list(feature)
            self._feature_map[feature_num] = pt
            if feature_num not in self._promoted_feature_nums:
                self._unlabeled[feature_num] = pt
            self._feature_counter += 1
            return self._feature_counter % self._redraw_every == 0

    def rebuild_pca_from_disk(self, registered_user_id: Optional[str] = None) -> bool:
        """Rebuild pca_model.pkl, reload coordinates, and refresh dictionary from disk."""
        from shigure_core.util.pca_model import build_pca_model, count_user_dirs

        face_models_dir = self._face_models_dir
        user_count = count_user_dirs(face_models_dir)
        if registered_user_id is None and user_count <= self._known_user_count:
            return False

        result = build_pca_model(face_models_dir, self._pca_path)
        if not result.success:
            return False

        with self._lock:
            self._known_user_count = user_count
            if registered_user_id:
                slot = auto_numbered_slot_from_user_id(registered_user_id)
                if slot is not None:
                    self._registration_phase_tracker.note_numbered_slot_on_disk(
                        slot
                    )
            self._transformer.reload(self._pca_path)
            self._dictionary = load_dictionary_points(face_models_dir, self._transformer)

            for fn, raw in list(self._raw_features.items()):
                pt = self._transformer.transform(raw)
                if pt is None:
                    continue
                self._feature_map[fn] = pt
                if fn in self._unlabeled:
                    self._unlabeled[fn] = pt

            for uid, points in list(self._labeled_new.items()):
                rebuilt: List[PcaPlotPoint] = []
                for point in points:
                    raw = self._raw_features.get(point.feature_num)
                    if raw is None:
                        rebuilt.append(point)
                        continue
                    pt = self._transformer.transform(raw)
                    if pt is not None:
                        rebuilt.append(
                            PcaPlotPoint(
                                x=pt[0], y=pt[1], feature_num=point.feature_num
                            )
                        )
                if rebuilt:
                    self._labeled_new[uid] = rebuilt

            # 新規登録ユーザーも今セッションの色付き点(labeled_new)を残す。
            # （ディスク全特徴の dictionary とは build_state 側で排他する）

        return True

    def reload_dictionary_from_disk(self) -> None:
        """Reload dictionary points from face_models without rebuilding PCA."""
        with self._lock:
            self._dictionary = load_dictionary_points(
                self._face_models_dir, self._transformer
            )
            disk_users = set(self._dictionary.keys())
            self._known_user_count = sum(
                1 for p in self._face_models_dir.glob('user_*') if p.is_dir()
            ) if self._face_models_dir.is_dir() else 0
            # ディスクから消えたユーザーのプロット状態も落とす
            for user_id in list(self._labeled_new.keys()):
                if user_id not in disk_users:
                    self._labeled_new.pop(user_id, None)
            for people_id, user_id in list(self._confirmed_people.items()):
                if user_id not in disk_users:
                    self._confirmed_people.pop(people_id, None)
            for user_id in list(self._present_last_seen.keys()):
                if user_id.startswith('user') and user_id not in disk_users:
                    self._present_last_seen.pop(user_id, None)

    def clear_labeled_new(self, user_id: str) -> None:
        with self._lock:
            self._labeled_new.pop(user_id, None)

    def set_show_full_dictionary(self, enabled: bool) -> None:
        """辞書全特徴の API 配信モードを切り替える."""
        with self._lock:
            self._show_full_dictionary = bool(enabled)

    @property
    def show_full_dictionary(self) -> bool:
        with self._lock:
            return self._show_full_dictionary

    def mark_present(self, user_id: str) -> None:
        """ユーザーが認識されたことを記録する（在室扱いにする）。認識フレームごとに呼ぶ。"""
        if not user_id or user_id in ('none', 'unknown'):
            return
        with self._lock:
            self._present_last_seen[user_id] = time.monotonic()

    def present_user_ids_locked(self) -> Set[str]:
        """在室タイムアウトを超えたユーザーを除去し、今映っている user_id 集合を返す（要ロック済み）。"""
        now = time.monotonic()
        expired = [
            user_id
            for user_id, seen in self._present_last_seen.items()
            if now - seen > self._presence_timeout
        ]
        for user_id in expired:
            self._present_last_seen.pop(user_id, None)
            # 色付け点は骨格ID(people_id)単位のセッションなので、ここでは消さない。
        return set(self._present_last_seen.keys())

    def present_user_ids(self) -> Set[str]:
        """今映っている user_id 集合を返す（退室分は除去済み）。"""
        with self._lock:
            return self.present_user_ids_locked()

    def present_people_ids_locked(self) -> Set[str]:
        """在室タイムアウトを超えた people を除去し、今映っている people_id 集合を返す（要ロック済み）。

        骨格IDが消えたときだけ、そのセッションの色付け点をリセットする。
        """
        now = time.monotonic()
        expired = [
            people_id
            for people_id, seen in self._present_people_last_seen.items()
            if now - seen > self._presence_timeout
        ]
        for people_id in expired:
            self._present_people_last_seen.pop(people_id, None)
            self._people_feature_nums.pop(people_id, None)
            user_id = self._confirmed_people.pop(people_id, None)
            if user_id:
                # 同じ骨格IDのセッションが終わったので色付け点を捨てる。
                # 別の骨格IDで再登場したときは未ラベルからやり直す。
                self._labeled_new.pop(user_id, None)
        return set(self._present_people_last_seen.keys())

    def present_unlabeled_fns_locked(self) -> Set[int]:
        """今映っている people が持つ unlabeled 特徴番号の集合を返す（要ロック済み）。

        確定済み people も含める（未ラベル点は常時表示するため）。
        """
        present_people = self.present_people_ids_locked()
        fns: Set[int] = set()
        for people_id in present_people:
            fns |= self._people_feature_nums.get(people_id, set())
        return fns

    def presence_signature(self) -> frozenset:
        """確定ユーザーと未確定 people を合わせた在室シグネチャ（変化検知用）。"""
        with self._lock:
            users = self.present_user_ids_locked()
            people = self.present_people_ids_locked()
            return frozenset(users) | frozenset(f'people:{p}' for p in people)

    def on_people_tracking(self, msg) -> None:
        """骨格追跡(/shigure/people_detection)から在室を更新する。

        顔が検出されなくても、確定済みユーザーは同じ骨格(people_id)が
        追跡されている限りプロットを維持する。
        """
        now = time.monotonic()
        with self._lock:
            for pose in msg.pose_key_points_list:
                people_id = pose.people_id
                # 辞書確定済み: 骨格が残っている限り在室（顔認識不要）。
                if people_id in self._confirmed_people:
                    self._present_last_seen[self._confirmed_people[people_id]] = now
                    # 骨格IDセッション維持（色付け点を消さないため）
                    self._present_people_last_seen[people_id] = now
                    continue
                # 未確定でも骨格が見えている間は people 在室を更新する。
                self._present_people_last_seen[people_id] = now
                # pose 側の確定名（末尾?なし）も在室扱い。
                face_name = (pose.face_name or '').strip()
                if (
                    face_name
                    and not face_name.endswith('?')
                    and face_name.startswith('user')
                    and face_name not in ('none', 'unknown')
                ):
                    self._present_last_seen[face_name] = now

    def on_recognition_history(self, msg) -> bool:
        """認識履歴を反映する.

        :return: 確定済み people の点を新規に色付けした場合 True（再配信が必要）
        """
        now = time.monotonic()
        promoted_any = False
        with self._lock:
            self._latest_history = msg
            for user in msg.users:
                people_id = user.people_id
                fns: Set[int] = set()
                for face in user.face_info:
                    if face.id.endswith('@profile'):
                        continue
                    fns.update(int(fn) for fn in face.features_num)
                # 未ラベル点は確定前後を問わず出し続ける（在室 people の特徴番号を追跡）。
                self._present_people_last_seen[people_id] = now
                self._people_feature_nums[people_id] = fns
                if people_id in self._confirmed_people:
                    # 確定済みユーザーの在室も更新し、新規点も色付けへ昇格する。
                    # （複数人同時確定後、片方だけ未ラベルのまま残るのを防ぐ）
                    user_id = self._confirmed_people[people_id]
                    self._present_last_seen[user_id] = now
                    if self._promote_fns_locked(user_id, fns):
                        promoted_any = True
        return promoted_any

    def _promote_fns_locked(self, user_id: str, candidate_fns: Set[int]) -> List[int]:
        """unlabeled にある候補特徴を labeled_new[user_id] へ昇格する（要ロック済み）."""
        if not user_id or not candidate_fns:
            return []
        if user_id not in self._labeled_new:
            self._labeled_new[user_id] = []
        existing_fns = {
            int(p.feature_num)
            for p in self._labeled_new[user_id]
            if p.feature_num is not None
        }
        promoted: List[int] = []
        for fn_int in sorted(fn for fn in candidate_fns if fn in self._unlabeled):
            if fn_int in existing_fns:
                self._unlabeled.pop(fn_int, None)
                self._promoted_feature_nums.add(fn_int)
                continue
            pt = self._feature_map.get(fn_int) or self._unlabeled.get(fn_int)
            if pt is not None:
                self._labeled_new[user_id].append(
                    PcaPlotPoint(x=pt[0], y=pt[1], feature_num=fn_int)
                )
            self._unlabeled.pop(fn_int, None)
            self._promoted_feature_nums.add(fn_int)
            promoted.append(fn_int)
        return promoted

    def on_dictionary_update(self, people_id: str, name: str) -> Optional[PcaSegmentClosed]:
        if not name or name == 'none':
            return None
        ctx = self._registration_phase_tracker.record_confirmation(
            people_id,
            name,
        )
        with self._lock:
            self._confirmed_people[people_id] = name
            # 確定直後から在室扱い（骨格追跡が来るまでの空白を埋める）。
            self._present_last_seen[name] = time.monotonic()
            # この people_id の未ラベル表示に使っている特徴を色付けする。
            # （face_id が unknown / user_* のどちらでも、確定前に出していた点を漏れなく昇格）
            candidate_fns: Set[int] = set(self._people_feature_nums.get(people_id, set()))
            if self._latest_history is not None:
                for user in self._latest_history.users:
                    if user.people_id != people_id:
                        continue
                    for face in user.face_info:
                        if face.id.endswith('@profile'):
                            continue
                        if not should_promote_face_for_user(face.id, name):
                            # 別ユーザー名バケットは history からは足さない。
                            # people_feature_nums 経由の点はそのまま候補に残す。
                            continue
                        candidate_fns.update(int(fn) for fn in face.features_num)
            promoted = self._promote_fns_locked(name, candidate_fns)
        reg_phase = ctx.registration_phase if ctx is not None else None
        conf_kind = ctx.confirmation_kind if ctx is not None else None
        return PcaSegmentClosed(
            timestamp=_now_iso(),
            people_id=people_id,
            user_id=name,
            promoted_feature_nums=promoted,
            registration_phase=reg_phase,
            confirmation_kind=conf_kind,
        )

    def _confirmation_meta_for_present_locked(
        self,
        present_people: Set[str],
    ) -> Tuple[Dict[str, RegistrationPhase], Dict[str, ConfirmationKind]]:
        """在室骨格に紐づくユーザーの registration_phase / confirmation_kind."""
        phases: Dict[str, RegistrationPhase] = {}
        kinds: Dict[str, ConfirmationKind] = {}
        for pid in present_people:
            user_id = self._confirmed_people.get(pid)
            if not user_id:
                continue
            phase = self._registration_phase_tracker.phase_for(pid, user_id)
            if phase is not None:
                phases[user_id] = phase
            kind = self._registration_phase_tracker.confirmation_kind_for(
                user_id
            )
            if kind is not None:
                kinds[user_id] = kind
        return phases, kinds

    def build_unlabeled_update(self) -> PcaUnlabeledUpdate:
        with self._lock:
            self._sequence += 1
            present_fns = self.present_unlabeled_fns_locked()
            unlabeled = [
                PcaPlotPoint(feature_num=fn, x=pt[0], y=pt[1])
                for fn, pt in sorted(self._unlabeled.items())
                if fn in present_fns
            ]
            # デバッグ: FeatureInfo 到着ごとの点数。顔が映っている間に出る。
            print(
                f'[pca][B:unlabeled_update] seq={self._sequence} '
                f'unlabeled_total={len(self._unlabeled)} present_fns={len(present_fns)} '
                f'unlabeled_shown={len(unlabeled)} '
                f'present_people={sorted(self._present_people_last_seen.keys())}',
                flush=True,
            )
            return PcaUnlabeledUpdate(
                timestamp=_now_iso(),
                sequence=self._sequence,
                unlabeled=unlabeled,
            )

    def build_trajectory_update(self) -> PcaTrajectoryUpdate:
        with self._lock:
            return PcaTrajectoryUpdate(
                timestamp=_now_iso(),
                trajectories_pre_confirm=self._build_trajectories_pre_confirm(),
            )

    def build_state(self) -> PcaPlotState:
        with self._lock:
            self._sequence += 1
            # 未確定 people の在室（＋その unlabeled 特徴番号）を先に確定させる。
            present_fns = self.present_unlabeled_fns_locked()
            trajectories = self._build_trajectories_pre_confirm()
            unlabeled = [
                PcaPlotPoint(feature_num=fn, x=pt[0], y=pt[1])
                for fn, pt in sorted(self._unlabeled.items())
                if fn in present_fns
            ]
            # 今映っているユーザーのプロットは骨格IDセッション単位。
            # - unlabeled: 確定前の点（確定済み people の点は昇格済みなので通常は出ない）
            # - labeled_new: 同じ骨格IDで確定した色付け点（骨格IDが生きている間は増えてよい）
            # - 骨格IDが消えたら色付け点はリセット（別骨格での再登場は未ラベルから）
            # - dictionary: show_full_dictionary=true のときのみ全特徴を配信
            present_people = self.present_people_ids_locked()
            # 在室骨格に紐づく確定ユーザーは、顔認識の短タイムアウトに依らず色付けを出す。
            confirmed_present = {
                user_id
                for pid, user_id in self._confirmed_people.items()
                if pid in present_people
            }
            present = self.present_user_ids_locked() | confirmed_present
            labeled_new = {
                k: list(v) for k, v in self._labeled_new.items() if k in present and v
            }
            # eliminate-low-quality-images 相当:
            # show_full_dictionary=true なら dictionary に全ユーザー特徴を載せる。
            # false ならライブ点のみ（dictionary は空）。
            if self._show_full_dictionary:
                dictionary = {k: list(v) for k, v in self._dictionary.items() if v}
            else:
                dictionary = {}
            dict_shown = sum(len(v) for v in dictionary.values())
            labeled_shown = len(labeled_new)
            # デバッグ: 点の生成有無と在室フィルタ通過後の件数を並べて出す。
            # unlabeled_total>0 かつ unlabeled_shown==0 なら「点はあるがフィルタで全除外」。
            print(
                f'[pca][A:build_state] seq={self._sequence} '
                f'show_full_dictionary={self._show_full_dictionary} '
                f'unlabeled_total={len(self._unlabeled)} present_fns={len(present_fns)} '
                f'unlabeled_shown={len(unlabeled)} '
                f'dict_total={len(self._dictionary)} dict_shown={dict_shown} '
                f'labeled_total={len(self._labeled_new)} labeled_shown={labeled_shown} '
                f'present_users={sorted(present)} '
                f'present_people={sorted(self._present_people_last_seen.keys())}',
                flush=True,
            )
            registration_phases, confirmation_kinds = (
                self._confirmation_meta_for_present_locked(present_people)
            )
            return PcaPlotState(
                timestamp=_now_iso(),
                sequence=self._sequence,
                dictionary=dictionary,
                labeled_new=labeled_new,
                unlabeled=unlabeled,
                trajectories_pre_confirm=trajectories,
                registration_phases=registration_phases,
                confirmation_kinds=confirmation_kinds,
            )

    def _build_trajectories_pre_confirm(self) -> List[PreConfirmTrajectory]:
        if self._latest_history is None:
            return []
        out: List[PreConfirmTrajectory] = []
        for user in self._latest_history.users:
            people_id = user.people_id
            if people_id in self._confirmed_people:
                continue
            # 退室（在室タイムアウト超過）した未確定 people の軌跡は出さない。
            if people_id not in self._present_people_last_seen:
                continue
            # 確定前は既存 user_* 照合結果も含め、未ラベル軌跡として描く。
            feature_nums: List[int] = []
            for face in user.face_info:
                if face.id.endswith('@profile'):
                    continue
                feature_nums.extend(int(fn) for fn in face.features_num)
            feature_nums = sorted(set(feature_nums))
            points: List[Point2D] = []
            for fn in feature_nums:
                pt = self._feature_map.get(fn)
                if pt is not None:
                    points.append(pt)
            if len(points) > self._trajectory_max_points:
                points = points[-self._trajectory_max_points :]
            if len(points) >= 2:
                out.append(
                    PreConfirmTrajectory(
                        people_id=people_id,
                        points=points,
                    )
                )
        return out


class PcaPlotHub:
    """Broadcast PCA plot JSON to WebSocket clients."""

    def __init__(self) -> None:
        self._clients: Set[Any] = set()
        self._lock = asyncio.Lock()
        self._thread_queue: queue.Queue[Dict[str, Any]] = queue.Queue()
        self._latest_state: Optional[Dict[str, Any]] = None

    async def start(self) -> None:
        asyncio.create_task(self._broadcast_loop())

    def enqueue(self, payload: Dict[str, Any]) -> None:
        self._thread_queue.put_nowait(payload)

    async def _broadcast_loop(self) -> None:
        while True:
            payload = await asyncio.to_thread(self._thread_queue.get)
            if payload.get('type') == 'pca_plot_state':
                self._latest_state = payload
            elif (
                payload.get('type') == 'pca_unlabeled_update'
                and self._latest_state is not None
            ):
                # unlabeled のみ更新。dictionary は最新 state を維持
                # （show_full_dictionary=true 時に全特徴が消えないようにする）。
                self._latest_state = {
                    **self._latest_state,
                    'unlabeled': payload.get('unlabeled', []),
                    'sequence': payload.get('sequence', self._latest_state.get('sequence', 0)),
                    'timestamp': payload.get(
                        'timestamp', self._latest_state.get('timestamp', '')
                    ),
                }
            elif (
                payload.get('type') == 'pca_trajectory_update'
                and self._latest_state is not None
            ):
                self._latest_state = {
                    **self._latest_state,
                    'trajectories_pre_confirm': payload.get(
                        'trajectories_pre_confirm', []
                    ),
                    'timestamp': payload.get('timestamp', self._latest_state['timestamp']),
                }
            async with self._lock:
                dead = []
                for ws in self._clients:
                    try:
                        await ws.send_json(payload)
                    except Exception:
                        dead.append(ws)
                for ws in dead:
                    self._clients.discard(ws)

    async def connect(self, websocket) -> None:
        await websocket.accept()
        async with self._lock:
            self._clients.add(websocket)
        if self._latest_state is not None:
            await websocket.send_json(self._latest_state)

    async def disconnect(self, websocket) -> None:
        async with self._lock:
            self._clients.discard(websocket)


def state_to_dict(state: PcaPlotState) -> Dict[str, Any]:
    return state.model_dump()


def unlabeled_update_to_dict(msg: PcaUnlabeledUpdate) -> Dict[str, Any]:
    return msg.model_dump()


def trajectory_update_to_dict(msg: PcaTrajectoryUpdate) -> Dict[str, Any]:
    return msg.model_dump()


def segment_closed_to_dict(msg: PcaSegmentClosed) -> Dict[str, Any]:
    return msg.model_dump()
