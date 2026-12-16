"""登録後の user_N（連番スロット）を rank-order 距離で既存ユーザーへ統合する.

Otto らの近似 rank-order 距離 D_m と単連結クラスタで、
コサイン閾値では橋が切れた分裂 ID を事後マージする。
"""

from __future__ import annotations

import json
import os
import re
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import faiss
import numpy as np

from shigure_core.util.face_models_dir import (
    MERGE_DISCARDED_SUBDIR,
    face_models_signature,
    is_rank_order_merge_source_user,
)

# 各特徴の上位 k 近傍（Otto 論文は k=200 規模）。
RANK_ORDER_K = 200
# 近似 D_m のマージ閾値（同一人物フォルダ内の典型値より低めに設定）。
RANK_ORDER_DM_THRESHOLD = 0.2
_FRONTAL_IDX_RE = re.compile(r'_(\d+)$')


def _normalize_l2(features: np.ndarray) -> np.ndarray:
    feats = np.asarray(features, dtype=np.float32)
    if feats.ndim == 1:
        feats = feats.reshape(1, -1)
    out = feats.copy()
    faiss.normalize_L2(out)
    return out


def load_frontal_gallery(
    face_models_dir: Path | str,
) -> Tuple[np.ndarray, List[Dict[str, object]]]:
    """face_models から正面 .npy を (N,D) とメタ情報へ読み込む."""
    base = Path(face_models_dir)
    rows: List[np.ndarray] = []
    meta: List[Dict[str, object]] = []
    if not base.is_dir():
        return np.zeros((0, 0), dtype=np.float32), meta

    for user_dir in sorted(base.glob('user_*')):
        if not user_dir.is_dir():
            continue
        user_id = user_dir.name
        for path in sorted(user_dir.glob('*.npy')):
            vec = np.squeeze(np.load(path).astype(np.float32))
            if vec.ndim != 1:
                continue
            rows.append(vec)
            meta.append({'user_id': user_id, 'path': str(path)})
    if not rows:
        return np.zeros((0, 0), dtype=np.float32), meta
    return np.stack(rows).astype(np.float32), meta


def _build_knn_neighbors(features: np.ndarray, k: int) -> np.ndarray:
    """各点の上位 k 近傍（自分自身は除外）."""
    n = features.shape[0]
    if n == 0:
        return np.zeros((0, 0), dtype=np.int64)
    k_eff = min(k, max(n - 1, 0))
    if k_eff <= 0:
        return np.zeros((n, 0), dtype=np.int64)

    normed = _normalize_l2(features)
    index = faiss.IndexFlatIP(normed.shape[1])
    index.add(normed)
    search_k = min(k_eff + 1, n)
    _, indices = index.search(normed, search_k)

    neighbors = np.full((n, k_eff), -1, dtype=np.int64)
    for i in range(n):
        picked: List[int] = []
        for col in range(search_k):
            j = int(indices[i, col])
            if j < 0 or j == i:
                continue
            picked.append(j)
            if len(picked) >= k_eff:
                break
        for t, j in enumerate(picked):
            neighbors[i, t] = j
    return neighbors


@dataclass
class GalleryRankOrderGraph:
    """rank-order 用の近傍グラフキャッシュ."""

    signature: Tuple
    neighbors: np.ndarray
    rank_matrix: np.ndarray
    in_topk: np.ndarray
    meta: List[Dict[str, object]]
    k: int
    tau: float


def _compute_dm_fast(
    i: int,
    j: int,
    neighbors: np.ndarray,
    rank_matrix: np.ndarray,
    in_topk: np.ndarray,
    k: int,
) -> float:
    """相互 top-k 2点間の近似 rank-order 距離 D_m."""
    o_ab = int(rank_matrix[i, j])
    o_ba = int(rank_matrix[j, i])
    if o_ab == 0 or o_ba == 0:
        return float('inf')
    limit_ab = min(o_ab, k)
    limit_ba = min(o_ba, k)

    # k-NN は自分自身を含めないため、相手 j が i のリストに現れたとき
    # in_topk[j, j] は常に False になる。論文同様 j 自身は順位 0 扱いで一致とみなす。
    da = 0
    for t in range(limit_ab):
        x = int(neighbors[i, t])
        if x < 0:
            break
        if x == j:
            continue
        if not in_topk[j, x]:
            da += 1
    db = 0
    for t in range(limit_ba):
        x = int(neighbors[j, t])
        if x < 0:
            break
        if x == i:
            continue
        if not in_topk[i, x]:
            db += 1
    denom = min(o_ab, o_ba)
    if denom <= 0:
        return float('inf')
    return (da + db) / float(denom)


def _build_rank_structures(
    neighbors: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """近傍行列から順位行列と top-k フラグを作る."""
    n = neighbors.shape[0]
    rank_matrix = np.zeros((n, n), dtype=np.int16)
    in_topk = np.zeros((n, n), dtype=bool)
    for i in range(n):
        for t in range(neighbors.shape[1]):
            j = int(neighbors[i, t])
            if j < 0:
                continue
            rank_matrix[i, j] = t + 1
            in_topk[i, j] = True
    return rank_matrix, in_topk


def build_gallery_rank_order_graph(
    face_models_dir: Path | str,
    *,
    k: int = RANK_ORDER_K,
    tau: float = RANK_ORDER_DM_THRESHOLD,
) -> GalleryRankOrderGraph:
    """face_models の rank-order 近傍グラフを構築する."""
    base = Path(face_models_dir)
    features, meta = load_frontal_gallery(base)
    signature = face_models_signature(base)
    n = features.shape[0]
    k_eff = min(k, max(n - 1, 0))
    if n == 0:
        return GalleryRankOrderGraph(
            signature=signature,
            neighbors=np.zeros((0, 0), dtype=np.int64),
            rank_matrix=np.zeros((0, 0), dtype=np.int16),
            in_topk=np.zeros((0, 0), dtype=bool),
            meta=meta,
            k=k_eff,
            tau=tau,
        )

    neighbors = _build_knn_neighbors(features, k_eff)
    rank_matrix, in_topk = _build_rank_structures(neighbors)
    return GalleryRankOrderGraph(
        signature=signature,
        neighbors=neighbors,
        rank_matrix=rank_matrix,
        in_topk=in_topk,
        meta=meta,
        k=k_eff,
        tau=tau,
    )


def _component_from_seeds(
    graph: GalleryRankOrderGraph,
    seed_indices: Sequence[int],
    tau: float,
) -> List[int]:
    """Seed 点から D_m <= tau の辺をたどって単連結成分を返す."""
    if not seed_indices:
        return []
    neighbors = graph.neighbors
    k = graph.k
    visited = set(int(i) for i in seed_indices)
    stack = list(visited)
    while stack:
        i = stack.pop()
        for t in range(neighbors.shape[1]):
            j = int(neighbors[i, t])
            if j < 0 or j in visited:
                continue
            if not (graph.in_topk[i, j] and graph.in_topk[j, i]):
                continue
            dm = _compute_dm_fast(
                i, j, neighbors, graph.rank_matrix, graph.in_topk, k
            )
            if dm > tau:
                continue
            visited.add(j)
            stack.append(j)
    return sorted(visited)


def _is_merge_source_user(user_id: str) -> bool:
    """マージのソース側（新規採番 user_N）."""
    return is_rank_order_merge_source_user(user_id)


def merge_plans_from_component(
    user_ids: Set[str],
) -> List[Tuple[str, str]]:
    """1成分内の user_id 集合から (source, target) のマージ計画を作る.

    - ソース: user_<数字>（連番スロット）のみ
    - ターゲット: 上記以外（user_hosoya 等）が成分内でちょうど1名
    - ターゲットが2名以上、またはソースのみ: 自動マージしない
    """
    sources = sorted(u for u in user_ids if _is_merge_source_user(u))
    targets = sorted(u for u in user_ids if not _is_merge_source_user(u))
    if not sources:
        return []
    if len(targets) != 1:
        return []
    target = targets[0]
    return [(src, target) for src in sources]


def find_merge_plans_for_new_user(
    face_models_dir: Path | str,
    trigger_user: str,
    *,
    k: int = RANK_ORDER_K,
    tau: float = RANK_ORDER_DM_THRESHOLD,
    graph: Optional[GalleryRankOrderGraph] = None,
) -> List[Tuple[str, str]]:
    """trigger_user を含む成分だけを見て、登録後マージ計画を返す."""
    if not _is_merge_source_user(trigger_user):
        return []

    if graph is None:
        graph = build_gallery_rank_order_graph(face_models_dir, k=k, tau=tau)
    meta = graph.meta
    n = len(meta)
    if n == 0:
        return []

    k_eff = min(k, max(n - 1, 0))
    if abs(graph.tau - tau) > 1e-9 or graph.k != k_eff:
        graph = build_gallery_rank_order_graph(face_models_dir, k=k, tau=tau)
    trigger_indices = [
        i for i, m in enumerate(meta) if m['user_id'] == trigger_user
    ]
    if not trigger_indices:
        return []

    component = _component_from_seeds(graph, trigger_indices, tau)
    users = {str(meta[i]['user_id']) for i in component}
    plans: List[Tuple[str, str]] = merge_plans_from_component(users)

    dedup: Dict[str, str] = {}
    for source, target in plans:
        dedup[source] = target
    return sorted(dedup.items())


def _max_frontal_index(user_dir: Path, user_id: str) -> int:
    prefix = f'{user_id}_'
    max_idx = 0
    for path in user_dir.glob(f'{prefix}*.npy'):
        stem = path.stem
        if not stem.startswith(prefix):
            continue
        suffix = stem[len(prefix):]
        if suffix.isdigit():
            max_idx = max(max_idx, int(suffix))
    return max_idx


def _sorted_frontal_npys(user_dir: Path) -> List[Path]:
    def key(path: Path) -> int:
        m = _FRONTAL_IDX_RE.search(path.stem)
        return int(m.group(1)) if m else 0

    return sorted(user_dir.glob('*.npy'), key=key)


def _make_merge_discard_archive_dir(
    face_models_dir: Path,
    source_user: str,
    target_user: str,
) -> Path:
    """1回のマージで破棄になるファイルを格納するディレクトリを作る."""
    ts = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    folder = f'{ts}_{source_user}_to_{target_user}'
    archive = face_models_dir / MERGE_DISCARDED_SUBDIR / folder
    archive.mkdir(parents=True, exist_ok=True)
    return archive


def _archive_discarded_pair(
    npy_path: Path,
    archive_dir: Path,
    *,
    subdir: str,
) -> None:
    """.npy と対応 .jpg をアーカイブへ移動する（元ファイルは残さない）."""
    dest_root = archive_dir / subdir
    dest_root.mkdir(parents=True, exist_ok=True)
    jpg_path = npy_path.with_suffix('.jpg')
    os.replace(npy_path, dest_root / npy_path.name)
    if jpg_path.is_file():
        dest_jpg = dest_root / jpg_path.name
        if dest_jpg.exists():
            jpg_path.unlink()
        else:
            os.replace(jpg_path, dest_jpg)


def _archive_jpg_only(
    jpg_path: Path,
    archive_dir: Path,
    *,
    subdir: str,
) -> None:
    """対になる .npy は既に移動済みで .jpg だけ余った場合のアーカイブ."""
    if not jpg_path.is_file():
        return
    dest_root = archive_dir / subdir
    dest_root.mkdir(parents=True, exist_ok=True)
    dest_jpg = dest_root / jpg_path.name
    if dest_jpg.exists():
        jpg_path.unlink()
    else:
        os.replace(jpg_path, dest_jpg)


def _discard_remaining_frontal(
    source_dir: Path,
    archive_dir: Path,
) -> int:
    """Source 直下に残った正面特徴・jpg をアーカイブし、退避した .npy 数を返す."""
    discarded = 0
    for src_npy in _sorted_frontal_npys(source_dir):
        _archive_discarded_pair(src_npy, archive_dir, subdir='frontal')
        discarded += 1
    return discarded


def _write_merge_discard_manifest(
    archive_dir: Path,
    *,
    source_user: str,
    target_user: str,
    moved_frontal: int,
    discarded_frontal: int,
) -> None:
    """退避内容のメタデータをアーカイブ直下に書く."""
    manifest = {
        'timestamp': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'source_user': source_user,
        'target_user': target_user,
        'moved_frontal': moved_frontal,
        'discarded_frontal': discarded_frontal,
        'reason': 'rank_order_merge',
    }
    path = archive_dir / 'manifest.json'
    path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )


def _remove_source_user_tree(source_dir: Path) -> None:
    """マージ後の source ユーザーフォルダを丸ごと削除する."""
    if source_dir.is_dir():
        shutil.rmtree(source_dir)


def merge_user_on_disk(
    face_models_dir: Path | str,
    source_user: str,
    target_user: str,
    *,
    max_frontal: int = 100,
    log_step: Optional[Callable[..., None]] = None,
) -> Tuple[int, int, str]:
    """Source を target へマージし、溢れ分はアーカイブして source フォルダを削除する.

    溢れ・削除となる正面 .npy/.jpg は ``face_models/merge_discarded/`` 以下へ退避する。

    :param log_step: 段階ログ用。``log_step(step_name, **fields)`` をマージ途中で呼ぶ。
    :return: (移動した正面枚数, アーカイブした正面枚数, アーカイブディレクトリのパス)
    """
    def _step(name: str, **fields: object) -> None:
        if log_step is not None:
            log_step(name, **fields)

    base = Path(face_models_dir)
    source_dir = base / source_user
    target_dir = base / target_user
    _step('disk_enter')
    if not source_dir.is_dir():
        _step('disk_skip', reason='source_missing')
        return 0, 0, ''
    target_dir.mkdir(parents=True, exist_ok=True)
    archive_dir = _make_merge_discard_archive_dir(
        base, source_user, target_user
    )
    _step('disk_archive_ready', archive=str(archive_dir))

    current = len(list(target_dir.glob('*.npy')))
    remaining = max(0, max_frontal - current)
    frontal_paths = _sorted_frontal_npys(source_dir)
    _step(
        'disk_frontal_plan',
        target_frontal_count=current,
        remaining_slots=remaining,
        source_frontal_count=len(frontal_paths),
    )

    next_idx = _max_frontal_index(target_dir, target_user) + 1
    moved = 0
    if remaining > 0:
        _step('disk_frontal_move_start')
        for src_npy in frontal_paths:
            if moved >= remaining:
                break
            src_jpg = src_npy.with_suffix('.jpg')
            dest_npy = target_dir / f'{target_user}_{next_idx}.npy'
            dest_jpg = target_dir / f'{target_user}_{next_idx}.jpg'
            os.replace(src_npy, dest_npy)
            if src_jpg.is_file():
                if dest_jpg.exists():
                    _archive_jpg_only(
                        src_jpg, archive_dir, subdir='frontal_duplicate_jpg'
                    )
                else:
                    os.replace(src_jpg, dest_jpg)
            next_idx += 1
            moved += 1
        _step('disk_frontal_move_done', moved=moved)

    _step('disk_profile_merge_start')
    _merge_profile_subdir(
        source_dir, target_dir, source_user, target_user, archive_dir
    )
    _step('disk_profile_merge_done')

    _step('disk_discard_remainder_start')
    discarded = _discard_remaining_frontal(source_dir, archive_dir)
    _step('disk_discard_remainder_done', discarded=discarded)

    _step('disk_manifest_write')
    _write_merge_discard_manifest(
        archive_dir,
        source_user=source_user,
        target_user=target_user,
        moved_frontal=moved,
        discarded_frontal=discarded,
    )
    _step('disk_source_tree_remove')
    _remove_source_user_tree(source_dir)
    _step('disk_exit', moved=moved, discarded=discarded)
    return moved, discarded, str(archive_dir)


def _merge_profile_subdir(
    source_dir: Path,
    target_dir: Path,
    source_user: str,
    target_user: str,
    archive_dir: Optional[Path] = None,
) -> None:
    """横顔 profile/ を target 側へ移す（上限なし）."""
    src_profile = source_dir / 'profile'
    if not src_profile.is_dir():
        return
    dst_profile = target_dir / 'profile'
    dst_profile.mkdir(parents=True, exist_ok=True)

    def prof_key(path: Path) -> int:
        m = re.search(r'_profile_(\d+)$', path.stem)
        return int(m.group(1)) if m else 0

    next_idx = 1
    for path in sorted(dst_profile.glob('*.npy'), key=prof_key):
        m = re.search(r'_profile_(\d+)$', path.stem)
        if m:
            next_idx = max(next_idx, int(m.group(1)) + 1)

    for src_npy in sorted(src_profile.glob('*.npy'), key=prof_key):
        src_jpg = src_npy.with_suffix('.jpg')
        dest_npy = dst_profile / f'{target_user}_profile_{next_idx}.npy'
        dest_jpg = dst_profile / f'{target_user}_profile_{next_idx}.jpg'
        os.replace(src_npy, dest_npy)
        if src_jpg.is_file():
            if dest_jpg.exists():
                if archive_dir is not None:
                    _archive_jpg_only(
                        src_jpg,
                        archive_dir,
                        subdir='profile_duplicate_jpg',
                    )
                else:
                    src_jpg.unlink()
            else:
                os.replace(src_jpg, dest_jpg)
        next_idx += 1

    _remove_dir_if_empty(src_profile)


def _remove_dir_if_empty(path: Path) -> None:
    if not path.is_dir():
        return
    if any(path.iterdir()):
        return
    path.rmdir()
