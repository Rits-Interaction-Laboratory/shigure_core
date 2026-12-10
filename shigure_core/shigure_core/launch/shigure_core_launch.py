"""YOLO11 + 顔認識パイプライン（既定 launch）。

launch 引数（フラグ類は「起動時の初期値」。稼働中は ros2 param set で切替可能）:
  debug_mode:=true/false    全ノードの is_debug_mode を制御（既定 true）。
                            true で各ノードの cv2 デバッグ窓を表示する（表示のみ。
                            顔データのディスク保存は save_registration で別管理）。
  enable_profile:=true/false true で横顔プロフィール特徴を /profile_feature_add に配信（既定 false）。
  save_image:=true/false    true で追跡デバッグ画像を people_tracking がローカルディスクに保存する
                            （手元解析用。既定 false）。Web配信は常時なので save_image とは無関係。
  save_registration:=true/false true で people_recognition が新規/更新の顔特徴・画像・
                            PCAモデルをディスク保存する（既定 false。is_debug_mode とは独立）。
  show_full_dictionary:=true/false
                            true で shigure_api の PCA 配信に辞書の全特徴点を含める（既定 false）。
                            稼働中は PUT /pca/show_full_dictionary でも切替可。
  push_face_models:=true/false
                            true で日本時間 3:00 に face_models を別リポジトリへ定時 push する
                            （既定 false。個人データ専用の private リポジトリ前提）。
  face_models_backup_repo:=<path>
                            push 先 git 作業コピー（既定 ~/face_models_after_Adaface）。
  terminal:=gnome-terminal/xterm/none
                            各ノードを開く端末エミュレータ（既定 gnome-terminal）。
                            Docker では xterm、ヘッドレス環境では none を指定する。
  record:=true/false        true で DB 保存系ノード（pose_save / record_event）も起動する（既定 false）。
  save_root_path:=<path>    record_event のイベント画像保存先（既定はノード側のデフォルト値）。

  ※ shigure_api（Web表示）は常時起動する。追跡デバッグ画像(現フレーム)は people_tracking が
    save_image に関係なく常に /shigure/tracking_debug_image へ配信する。save_image はこの画像を
    ローカルディスクにも保存するかどうかだけを制御する。

実行中の切替（再起動不要）:
  ros2 param set /people_recognition_node save_registration false  # 顔データのディスク保存を停止
  ros2 param set /people_tracking_node    save_image        false  # 追跡画像のローカル保存を停止（Web配信は継続）
  ros2 param set /people_tracking_node    enable_profile_insightface false  # 横顔特徴の配信を停止
  ros2 param set /people_tracking_node    is_debug_mode     true   # デバッグ窓の表示（保存はしない）
  curl -X PUT 'http://localhost:8765/pca/show_full_dictionary?enabled=true'  # 辞書全特徴の PCA 配信

例:
  ros2 launch shigure_core shigure_core_launch.py
  ros2 launch shigure_core shigure_core_launch.py debug_mode:=true save_registration:=true
  ros2 launch shigure_core shigure_core_launch.py show_full_dictionary:=true
  ros2 launch shigure_core shigure_core_launch.py terminal:=xterm record:=true  # Docker と同等の構成
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch_ros.actions import Node


def _to_bool(value: str) -> bool:
    """launch引数の文字列をboolへ変換します."""
    return value.lower() in ('true', '1', 'yes')


def _make_prefix(terminal: str, title: str) -> str:
    """端末エミュレータ種別からノード起動prefixを作ります."""
    if terminal == 'gnome-terminal':
        return f"gnome-terminal --tab -t '{title}' --"
    if terminal == 'xterm':
        return f"xterm -T '{title}' -e"
    return ''


def _setup_nodes(context):
    """launch引数を解決してノード一覧を構築します."""
    debug_mode = _to_bool(context.launch_configurations['debug_mode'])
    enable_profile = _to_bool(context.launch_configurations['enable_profile'])
    save_image = _to_bool(context.launch_configurations['save_image'])
    save_registration = _to_bool(context.launch_configurations['save_registration'])
    record = _to_bool(context.launch_configurations['record'])
    terminal = context.launch_configurations['terminal']
    save_root_path = context.launch_configurations['save_root_path']
    show_full_dictionary = _to_bool(context.launch_configurations['show_full_dictionary'])
    push_face_models_flag = _to_bool(
        context.launch_configurations['push_face_models']
    )
    face_models_backup_repo = context.launch_configurations[
        'face_models_backup_repo'
    ]

    is_debug = {'is_debug_mode': debug_mode}

    def make_node(executable, package='shigure_core', parameters=None, arguments=None):
        kwargs = {}
        prefix = _make_prefix(terminal, executable)
        if prefix:
            kwargs['prefix'] = prefix
        if parameters:
            kwargs['parameters'] = parameters
        if arguments:
            kwargs['arguments'] = arguments
        return Node(package=package, executable=executable, **kwargs)

    nodes = [
        make_node('yolox_object_detection', parameters=[is_debug]),
        make_node('object_tracking', parameters=[is_debug]),
        make_node('people_tracking', parameters=[
            is_debug,
            {'focal_length': 1.0},
            {'save_image': save_image},
            {'enable_profile_insightface': enable_profile},
        ]),
        # 顔認識（/face_recognition/results, /feature_info, /dictionary_update を配信）
        # is_debug_mode は表示用。顔特徴/画像のディスク保存は save_registration で制御する。
        make_node('people_recognition', parameters=[
            is_debug,
            {
                'save_registration': save_registration,
                'face_models_backup_repo': face_models_backup_repo,
                'push_face_models_after_rank_order_merge': save_registration,
                'rank_order_merge_require_approval': save_registration,
            },
        ]),
        make_node('contact_detection', parameters=[is_debug]),
    ]

    # 顔辞書の定時バックアップ（コード用リポジトリとは別の private リポジトリへ）
    if push_face_models_flag:
        nodes.append(make_node('face_models_push', parameters=[{
            'enabled': True,
            'repo_dir': face_models_backup_repo,
            'push_hour_jst': 3,
        }]))

    # Web API（常駐）。people_tracking が /shigure/tracking_debug_image を常時配信するので、
    # WebUI ではいつでも現フレームの追跡画像を確認できる。サーバ自体はストレージを消費しない。
    api_args = (
        ['--show-full-dictionary']
        if show_full_dictionary
        else ['--no-show-full-dictionary']
    )
    nodes.append(make_node('shigure_api', package='shigure_api', arguments=api_args))

    # DB 保存系（record:=true のときのみ起動）
    if record:
        nodes.append(make_node('pose_save'))
        record_event_params = [is_debug]
        if save_root_path:
            record_event_params.append({'save_root_path': save_root_path})
        nodes.append(make_node('record_event', parameters=record_event_params))

    return nodes


def generate_launch_description():
    """launch定義を生成します."""
    return LaunchDescription([
        DeclareLaunchArgument(
            'debug_mode',
            default_value='true',
            description='true のとき全ノードの is_debug_mode を有効化（cv2デバッグ窓の表示のみ。'
                        '顔データのディスク保存は save_registration で別管理）。',
        ),
        DeclareLaunchArgument(
            'enable_profile',
            default_value='false',
            description='true のとき横顔プロフィール特徴を /profile_feature_add に配信する（横顔学習）。',
        ),
        DeclareLaunchArgument(
            'save_image',
            default_value='false',
            description='true のとき追跡デバッグ画像を people_tracking がローカルディスクに保存する'
                        '（手元解析用。Web配信は常時なので save_image とは無関係）。',
        ),
        DeclareLaunchArgument(
            'save_registration',
            default_value='false',
            description='true のとき people_recognition が新規/更新の顔特徴・画像・PCAモデルを'
                        'ディスクへ保存する（is_debug_mode とは独立）。',
        ),
        DeclareLaunchArgument(
            'show_full_dictionary',
            default_value='false',
            description='true のとき shigure_api の PCA 配信に face_models 辞書の全特徴点を含める。',
        ),
        DeclareLaunchArgument(
            'push_face_models',
            default_value='false',
            description='true のとき日本時間 3:00 に face_models を別 private リポジトリへ定時 push する。',
        ),
        DeclareLaunchArgument(
            'face_models_backup_repo',
            default_value='~/face_models_after_Adaface',
            description='face_models バックアップ用 git 作業コピーのパス。',
        ),
        DeclareLaunchArgument(
            'terminal',
            default_value='gnome-terminal',
            description='各ノードを開く端末エミュレータ（gnome-terminal / xterm / none）。',
        ),
        DeclareLaunchArgument(
            'record',
            default_value='false',
            description='true のとき DB 保存系ノード（pose_save / record_event）も起動する。',
        ),
        DeclareLaunchArgument(
            'save_root_path',
            default_value='',
            description='record_event のイベント画像保存先（未指定ならノード側のデフォルト値）。',
        ),
        OpaqueFunction(function=_setup_nodes),
    ])
