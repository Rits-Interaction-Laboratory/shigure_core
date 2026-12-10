"""顔モデルの保存先を全ノードで共通化するユーティリティ."""

from __future__ import annotations

import os
import re
from collections import defaultdict
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Set, Tuple

RegistrationPhase = Literal['first_skeleton', 'returning_skeleton']
ConfirmationKind = Literal['new_numbered', 'existing_numbered', 'named_existing']

# 正面: '{任意接頭辞}_{連番}' / 横顔: '{任意接頭辞}_profile_{連番}'
_FRONTAL_STEM_RE = re.compile(r'^(?P<prefix>.+)_(?P<idx>\d+)$')
_PROFILE_STEM_RE = re.compile(r'^(?P<prefix>.+)_profile_(?P<idx>\d+)$')
_PENDING_NEW_USER_RE = re.compile(r'^user_new(\d+)$')
_AUTO_NUMBERED_USER_RE = re.compile(r'^user_(\d+)$')
# rank-order マージで退避するアーカイブ（定時 push でも同期対象）
MERGE_DISCARDED_SUBDIR = 'merge_discarded'


def is_pending_new_user_id(user_id: str) -> bool:
    """登録中の一時 ID（user_newN）かどうか."""
    return bool(_PENDING_NEW_USER_RE.match(user_id))


def canonical_user_id(user_id: str) -> str:
    """user_newN を確定後の user_N に変換する。それ以外はそのまま."""
    matched = _PENDING_NEW_USER_RE.match(user_id)
    if matched:
        return f'user_{matched.group(1)}'
    return user_id


def auto_numbered_slot_from_user_id(user_id: str) -> Optional[int]:
    """user_newN / user_N の連番スロット N。名前付きユーザーは None."""
    matched = _PENDING_NEW_USER_RE.match(user_id)
    if matched:
        return int(matched.group(1))
    return auto_numbered_user_index(user_id)


def numbered_slots_from_face_models_dir(
    face_models_dir: Path | str,
) -> Set[int]:
    """face_models 上に既に存在する連番 user_N のスロット番号集合."""
    base = Path(face_models_dir)
    slots: Set[int] = set()
    if not base.is_dir():
        return slots
    for user_dir in base.glob('user_*'):
        if not user_dir.is_dir():
            continue
        idx = auto_numbered_user_index(user_dir.name)
        if idx is not None:
            slots.add(idx)
    return slots


@dataclass(frozen=True)
class UserConfirmationContext:
    """辞書確定1回分の API 向けメタデータ."""

    registration_phase: Optional[RegistrationPhase]
    confirmation_kind: ConfirmationKind


class NewUserSkeletonPhaseTracker:
    """連番 user の初回骨格 vs 別骨格再確定を追跡する（デバッグ表示・API 共通）."""

    def __init__(
        self,
        numbered_slots_on_disk: Optional[Set[int]] = None,
    ) -> None:
        self._slots_on_disk_at_start: Set[int] = set(
            numbered_slots_on_disk or []
        )
        self._slots_became_existing: Set[int] = set()
        self._first_confirmed_people_by_slot: Dict[int, str] = {}
        self._returning_slots: Set[int] = set()

    def note_numbered_slot_on_disk(self, slot: int) -> None:
        """保存完了後など、連番スロットがディスク上に存在するようになったとき."""
        self._slots_on_disk_at_start.add(slot)
        self._slots_became_existing.add(slot)

    def _confirmation_kind_for_slot(self, slot: int) -> ConfirmationKind:
        if (
            slot in self._slots_on_disk_at_start
            or slot in self._slots_became_existing
        ):
            return 'existing_numbered'
        return 'new_numbered'

    def record_confirmation(
        self,
        people_id: str,
        user_id: str,
    ) -> Optional[UserConfirmationContext]:
        """確定を記録し、骨格フェーズと新規/既存種別を返す."""
        if not people_id or ',' in people_id:
            return None
        if not user_id or user_id == 'none' or not user_id.startswith('user'):
            return None
        slot = auto_numbered_slot_from_user_id(user_id)
        if slot is None:
            return UserConfirmationContext(
                registration_phase=None,
                confirmation_kind='named_existing',
            )
        kind = self._confirmation_kind_for_slot(slot)
        first_pid = self._first_confirmed_people_by_slot.get(slot)
        if first_pid is None:
            self._first_confirmed_people_by_slot[slot] = people_id
            phase: RegistrationPhase = 'first_skeleton'
        elif first_pid != people_id:
            self._returning_slots.add(slot)
            phase = 'returning_skeleton'
        else:
            phase = 'first_skeleton'
        if kind == 'new_numbered':
            self._slots_became_existing.add(slot)
        return UserConfirmationContext(
            registration_phase=phase,
            confirmation_kind=kind,
        )

    def phase_for(
        self,
        people_id: str,
        user_id: str,
    ) -> Optional[RegistrationPhase]:
        """現在の (people_id, user_id) に対する登録フェーズ（連番のみ）."""
        if not people_id or ',' in people_id:
            return None
        slot = auto_numbered_slot_from_user_id(user_id)
        if slot is None:
            return None
        if slot in self._returning_slots:
            return 'returning_skeleton'
        first_pid = self._first_confirmed_people_by_slot.get(slot)
        if first_pid is None:
            return 'first_skeleton'
        if first_pid == people_id:
            return 'first_skeleton'
        return 'returning_skeleton'

    def use_canonical_display(
        self,
        slot: int,
        people_id: Optional[str],
    ) -> bool:
        """デバッグラベルが user_N（new なし）か."""
        if slot in self._returning_slots:
            return True
        if not people_id or ',' in people_id:
            return False
        first_pid = self._first_confirmed_people_by_slot.get(slot)
        if first_pid is None:
            return False
        return first_pid != people_id

    def confirmation_kind_for(
        self,
        user_id: str,
    ) -> Optional[ConfirmationKind]:
        """user_id の確定種別（連番 / 名前付き）."""
        if not user_id or user_id == 'none':
            return None
        slot = auto_numbered_slot_from_user_id(user_id)
        if slot is None:
            if user_id.startswith('user'):
                return 'named_existing'
            return None
        return self._confirmation_kind_for_slot(slot)


class DebugNewUserLabelState:
    """デバッグ枠ラベル: 新規連番は初回骨格での確定までは user_newN、別骨格で再確定後は user_N.

    辞書・ディスク上の ID（user_N 等）は変えず、追跡デバッグ画像の表示のみ切り替える。
    人体が画面外に出ただけでは new は外さない。
    """

    def __init__(self) -> None:
        self._phase = NewUserSkeletonPhaseTracker()

    def update_visible_pending_users(self, pending_ids: Set[str]) -> None:
        """後方互換のため残す。表示切替には使わない."""
        del pending_ids

    def register_confirmation(self, people_id: str, user_id: str) -> None:
        """/dictionary_update で確定した (people_id, user_id) を記録する."""
        self._phase.record_confirmation(people_id, user_id)

    def label_for_face_name(
        self,
        face_name: str,
        people_id: Optional[str] = None,
    ) -> str:
        """face_name をデバッグ表示用文字列へ変換する."""
        if not face_name:
            return face_name
        tentative = face_name.endswith('?')
        base = face_name[:-1] if tentative else face_name
        slot = auto_numbered_slot_from_user_id(base)
        if slot is not None:
            if self._phase.use_canonical_display(slot, people_id):
                base = f'user_{slot}'
            else:
                base = f'user_new{slot}'
        return base + ('?' if tentative else '')


def pending_user_id_from_face_name(face_name: str) -> Optional[str]:
    """face_name から新規連番 user_N（またはレガシー user_newN）を取り出す."""
    if not face_name:
        return None
    base = face_name[:-1] if face_name.endswith('?') else face_name
    if is_auto_numbered_user_id(base):
        return base
    if is_pending_new_user_id(base):
        return base
    return None


def collect_visible_pending_user_ids(face_names: List[str]) -> Set[str]:
    """複数 face_name から画面上の user_newN 集合を作る."""
    pending: Set[str] = set()
    for face_name in face_names:
        user_id = pending_user_id_from_face_name(face_name)
        if user_id is not None:
            pending.add(user_id)
    return pending


def auto_numbered_user_index(user_id: str) -> Optional[int]:
    """user_<数字> の連番を返す。該当しなければ None."""
    matched = _AUTO_NUMBERED_USER_RE.match(user_id)
    if matched is None:
        return None
    return int(matched.group(1))


def is_auto_numbered_user_id(user_id: str) -> bool:
    """自動採番スロット user_N か（user_newN や user_hosoya は含まない）."""
    return auto_numbered_user_index(user_id) is not None


def is_rank_order_merge_source_user(user_id: str) -> bool:
    """rank-order で既存名へ統合しうるソース ID（新規採番の user_N のみ）."""
    return is_auto_numbered_user_id(user_id)


def get_face_models_dir() -> Path:
    """環境変数、またはソース内の既定ディレクトリから保存先を返す."""
    configured_dir = os.environ.get('SHIGURE_FACE_MODELS_DIR')
    if configured_dir:
        return Path(configured_dir).expanduser()

    module_root = Path(__file__).resolve().parent.parent
    return module_root / 'nodes' / 'face_models'


def face_models_signature(face_models_dir: Path | str | None = None) -> Tuple:
    """face_models 配下の user_* 構成を表すシグネチャを返す.

    ディレクトリ削除・追加・中の .npy 増減を検知するために使う。
    """
    base = Path(face_models_dir) if face_models_dir is not None else get_face_models_dir()
    if not base.is_dir():
        return ()

    entries = []
    for user_dir in sorted(base.glob('user_*')):
        if not user_dir.is_dir():
            continue
        frontal = list(user_dir.glob('*.npy'))
        profile_dir = user_dir / 'profile'
        profile = list(profile_dir.glob('*.npy')) if profile_dir.is_dir() else []
        mtimes = []
        for path in frontal + profile:
            try:
                mtimes.append(path.stat().st_mtime_ns)
            except OSError:
                continue
        try:
            dir_mtime = user_dir.stat().st_mtime_ns
        except OSError:
            dir_mtime = 0
        entries.append(
            (
                user_dir.name,
                len(frontal),
                len(profile),
                max(mtimes) if mtimes else dir_mtime,
            )
        )
    return tuple(entries)


def _sync_dir_file_prefixes(dir_path: Path, user_id: str, *, profile: bool) -> int:
    """1ディレクトリ内のファイル接頭辞を user_id に揃える.

    :return: リネームしたファイル数
    """
    if not dir_path.is_dir():
        return 0

    by_stem: Dict[str, List[Path]] = defaultdict(list)
    for path in dir_path.iterdir():
        if path.is_file():
            by_stem[path.stem].append(path)

    occupied: Set[int] = set()
    mismatched: List[Tuple[str, int, List[Path]]] = []
    pattern = _PROFILE_STEM_RE if profile else _FRONTAL_STEM_RE

    for stem, paths in by_stem.items():
        matched = pattern.match(stem)
        if matched is None:
            continue
        idx = int(matched.group('idx'))
        prefix = matched.group('prefix')
        if prefix == user_id:
            occupied.add(idx)
            continue
        mismatched.append((stem, idx, paths))

    if not mismatched:
        return 0

    next_idx = (max(occupied) + 1) if occupied else 1
    renamed = 0
    for stem, old_idx, paths in sorted(mismatched, key=lambda item: item[1]):
        if old_idx not in occupied:
            new_idx = old_idx
        else:
            while next_idx in occupied:
                next_idx += 1
            new_idx = next_idx
            next_idx += 1
        occupied.add(new_idx)

        new_stem = (
            f'{user_id}_profile_{new_idx}' if profile else f'{user_id}_{new_idx}'
        )
        if new_stem == stem:
            continue

        for path in paths:
            dest = path.with_name(new_stem + path.suffix)
            if dest.exists():
                # 占有管理の不整合時はスキップしてデータ破壊を避ける
                continue
            path.rename(dest)
            renamed += 1
    return renamed


def sync_user_file_prefixes(user_dir: Path | str) -> int:
    """ユーザーディレクトリ名に合わせて特徴・画像ファイル名の接頭辞を更新する.

    例: face_models/user_aono/user_new1_1.npy → user_aono_1.npy
    同名衝突時は既存の最大連番の続きへ振り直す。
    profile/ 配下の横顔ファイルも同様に処理する。

    :return: リネームしたファイル数
    """
    user_path = Path(user_dir)
    if not user_path.is_dir():
        return 0
    user_id = user_path.name
    if not user_id.startswith('user_'):
        return 0

    renamed = _sync_dir_file_prefixes(user_path, user_id, profile=False)
    renamed += _sync_dir_file_prefixes(user_path / 'profile', user_id, profile=True)
    return renamed


def rename_user_id_on_disk(
    face_models_dir: Path | str,
    old_user_id: str,
    new_user_id: str,
) -> bool:
    """ユーザーディレクトリ名を変更し、配下ファイルの接頭辞も揃える.

    :return: リネームに成功したら True（変更なし・衝突時は False）
    """
    if old_user_id == new_user_id:
        return False
    base = Path(face_models_dir)
    source = base / old_user_id
    dest = base / new_user_id
    if not source.is_dir():
        return False
    if dest.exists():
        return False
    source.rename(dest)
    sync_user_file_prefixes(dest)
    return True


def migrate_user_new_directories(
    face_models_dir: Path | str | None = None,
) -> List[Tuple[str, str]]:
    """face_models 配下の user_new* を user_* へ一括リネームする.

    :return: 成功した (旧ID, 新ID) のリスト
    """
    base = Path(face_models_dir) if face_models_dir is not None else get_face_models_dir()
    if not base.is_dir():
        return []

    migrations: List[Tuple[str, str]] = []
    for user_dir in sorted(base.glob('user_new*')):
        if not user_dir.is_dir():
            continue
        old_id = user_dir.name
        new_id = canonical_user_id(old_id)
        if new_id == old_id:
            continue
        if rename_user_id_on_disk(base, old_id, new_id):
            migrations.append((old_id, new_id))
    return migrations


def sync_all_user_file_prefixes(face_models_dir: Path | str | None = None) -> int:
    """face_models 配下の全 user_* についてファイル接頭辞をディレクトリ名に揃える.

    ディレクトリを手動リネームしたあと、中の user_newN_* が古いまま残るのを解消する。

    :return: リネームしたファイル総数
    """
    base = Path(face_models_dir) if face_models_dir is not None else get_face_models_dir()
    if not base.is_dir():
        return 0
    total = 0
    for user_dir in sorted(base.glob('user_*')):
        if user_dir.is_dir():
            total += sync_user_file_prefixes(user_dir)
    return total


def main() -> None:
    """CLI: face_models の user_new* を user_* へ移行しファイル接頭辞を揃える."""
    import argparse

    parser = argparse.ArgumentParser(
        description='user_new* ディレクトリを user_* にリネームしファイル名を同期する',
    )
    parser.add_argument(
        'face_models_dir',
        nargs='?',
        type=Path,
        default=None,
        help='face_models パス（未指定なら既定ディレクトリ）',
    )
    args = parser.parse_args()
    base = args.face_models_dir if args.face_models_dir is not None else get_face_models_dir()
    migrated = migrate_user_new_directories(base)
    synced = sync_all_user_file_prefixes(base)
    if migrated:
        for old_id, new_id in migrated:
            print(f'migrated: {old_id} -> {new_id}')
    else:
        print('no user_new* directories to migrate')
    print(f'synced file prefixes: {synced} rename(s)')


if __name__ == '__main__':
    main()
