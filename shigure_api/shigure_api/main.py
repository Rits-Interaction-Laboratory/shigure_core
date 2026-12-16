"""Entry point: ROS bridge thread + uvicorn."""

from __future__ import annotations

import argparse
import os
import threading
from pathlib import Path

import uvicorn

from shigure_api.config import (
    API_HOST,
    API_PORT,
    FACE_MODELS_DIR,
    IPHONE_IMAGE_TOPIC,
    IPHONE_MODE,
    PCA_SHOW_FULL_DICTIONARY,
)
from shigure_api.iphone_image_ingress import run_iphone_image_ingress
from shigure_api.ros_bridge import run_ros_bridge


def main() -> None:
    parser = argparse.ArgumentParser(description='Shigure FastAPI + ROS event bridge')
    parser.add_argument('--host', default=API_HOST, help='Bind host (use 0.0.0.0 for LAN)')
    parser.add_argument('--port', type=int, default=API_PORT, help='HTTP/WebSocket port')
    parser.add_argument(
        '--face-models-dir',
        default=str(FACE_MODELS_DIR),
        help='Path to face_models directory',
    )
    parser.add_argument(
        '--show-full-dictionary',
        action=argparse.BooleanOptionalAction,
        default=PCA_SHOW_FULL_DICTIONARY,
        help='PCA API に face_models 辞書の全特徴点を含めて配信する'
             '（eliminate-low-quality-images の dictionary 配信相当）',
    )
    # ros2 launch経由では --ros-args 等が付与されるため、未知の引数は無視する
    args, _ = parser.parse_known_args()

    import shigure_api.config as config
    from shigure_api.app import (
        app,
        entry_hub,
        hub,
        init_pca_builder,
        list_user_names,
        pca_hub,
        tracking_debug_hub,
        user_names_hub,
    )
    from shigure_api.pca_plot import state_to_dict

    config.FACE_MODELS_DIR = Path(args.face_models_dir).expanduser()
    config.PCA_SHOW_FULL_DICTIONARY = bool(args.show_full_dictionary)
    pca_builder = init_pca_builder(config.FACE_MODELS_DIR)

    pca_hub.enqueue(state_to_dict(pca_builder.build_state()))

    stop_event = threading.Event()

    def on_event(event) -> None:
        hub.enqueue(event)

    def on_pca_payload(payload: dict) -> None:
        pca_hub.enqueue(payload)

    def on_tracking_debug(payload: dict) -> None:
        tracking_debug_hub.enqueue(payload)

    def on_recognition_scores(payload: dict) -> None:
        hub.enqueue_recognition_scores(payload)

    def on_entry(entry) -> None:
        entry_hub.enqueue(entry)
        # 入室通知と同じ確定タイミングで、名前だけの全ユーザー一覧も送る。
        user_names_hub.enqueue(
            list_user_names(config.FACE_MODELS_DIR, extra_user_id=entry.user_id)
        )

    from shigure_api.app import rank_order_merge_hub

    def on_rank_order_merge_proposal(payload: dict) -> None:
        rank_order_merge_hub.enqueue(payload)

    iphone_ingress_thread = threading.Thread(
        target=run_iphone_image_ingress,
        args=(stop_event,),
        name='shigure_iphone_image_ingress',
        daemon=True,
    )
    iphone_ingress_thread.start()

    ros_thread = threading.Thread(
        target=run_ros_bridge,
        args=(on_event, stop_event),
        kwargs={
            'pca_builder': pca_builder,
            'on_pca_payload': on_pca_payload,
            'on_tracking_debug': on_tracking_debug,
            'on_recognition_scores': on_recognition_scores,
            'on_entry': on_entry,
            'on_rank_order_merge_proposal': on_rank_order_merge_proposal,
        },
        name='shigure_ros_bridge',
        daemon=True,
    )
    ros_thread.start()

    ros_domain = os.environ.get('ROS_DOMAIN_ID', '(unset → DDS default 0)')
    print(
        f'ROS_DOMAIN_ID={ros_domain}  '
        f'Shigure API: http://{args.host}:{args.port}  '
        f'iPhone ingress POST: http://{args.host}:{args.port}/api/iphone/frame  '
        f'iPhone ingress WS: ws://{args.host}:{args.port}/ws/iphone/frame  '  # noqa: E501
        f'IPHONE(iphone_mode)={IPHONE_MODE}  '
        f'ROS iPhone image topic: {IPHONE_IMAGE_TOPIC}  '
        f'WebSocket: ws://{args.host}:{args.port}/ws/events  '
        f'Entries: ws://{args.host}:{args.port}/ws/entries  '
        f'User names: ws://{args.host}:{args.port}/ws/user_names  '
        f'Rank-order merge: ws://{args.host}:{args.port}/ws/rank_order_merge  '
        f'PCA plot: ws://{args.host}:{args.port}/ws/pca_plot  '
        f'Tracking debug: ws://{args.host}:{args.port}/ws/tracking_debug  '
        f'Tracking debug stats: ws://{args.host}:{args.port}/ws/tracking_debug_stats  '
        f'face_models={config.FACE_MODELS_DIR}  '
        f'show_full_dictionary={config.PCA_SHOW_FULL_DICTIONARY}'
    )

    try:
        # 文字列 'shigure_api.app:app' だと再 import で Hub が二重化し、
        # ROS コールバックと WebSocket が別インスタンスを見ることがある。
        # 同じモジュールの app オブジェクトを直接渡す。
        uvicorn.run(
            app,
            host=args.host,
            port=args.port,
            log_level='info',
        )
    finally:
        stop_event.set()
        iphone_ingress_thread.join(timeout=5.0)
        ros_thread.join(timeout=5.0)


if __name__ == '__main__':
    main()
