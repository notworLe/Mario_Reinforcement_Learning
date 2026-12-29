import sys
from pathlib import Path
from typing import Any

import gymnasium as gym
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]                   # -> Path(".../Mario_Reinforcement_Learning")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))                            # -> cho phép import `src.config` từ bất kỳ cwd nào

from src.config import DEFAULT_SEED, get_rng, set_seed            # -> dùng chung RNG & seed từ root/src/config.py

LAB2_ROOT = Path(__file__).resolve().parents[1]                   # -> Path(".../labs/lab2")
DEFAULT_CONFIG_PATH = LAB2_ROOT / "configs" / "frozenlake_4x4_slippery.yaml"  # -> Path file YAML mặc định
ACTION_ARROWS = {0: "L", 1: "D", 2: "R", 3: "U"}                  # -> dict[int, str] ánh xạ mã action -> ký hiệu hướng


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Đọc file cấu hình YAML thành từ điển tham số.

    :param config_path: Đường dẫn tới file YAML; nếu ``None`` thì dùng ``DEFAULT_CONFIG_PATH``.
    :type config_path: str | Path | None
    :return: Từ điển cấu hình gồm các khóa ``seed``, ``env``, ``train``, ``eval``, ``output`` và ``_config_path``.
    :rtype: dict
    """
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH  # -> Path tới file YAML
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)                                   # -> dict các khối seed / env / train / eval
    cfg["_config_path"] = str(path)                               # -> gắn thêm đường dẫn file để log khi chạy
    return cfg                                                    # -> dict cấu hình đầy đủ


def make_env(cfg: dict[str, Any], render_mode: str | None = None) -> gym.Env:
    """Khởi tạo môi trường Gymnasium từ khối ``env`` trong config YAML.

    :param cfg: Từ điển cấu hình đọc từ ``load_config()``.
    :type cfg: dict
    :param render_mode: Chế độ hiển thị của Gymnasium (vd ``"human"``, ``"rgb_array"`` hoặc ``None``).
    :type render_mode: str | None
    :return: Đối tượng môi trường Gymnasium (vd ``FrozenLake-v1``, ``Discrete(16)``, ``Discrete(4)``).
    :rtype: gym.Env
    """
    env_cfg = cfg["env"]                                          # -> dict vd: {'id': 'FrozenLake-v1', 'map_name': '4x4', 'is_slippery': True}
    kwargs = {k: v for k, v in env_cfg.items() if k != "id"}      # -> dict tham số truyền vào gym.make (bỏ khóa 'id')
    if render_mode is not None:
        kwargs["render_mode"] = render_mode                       # -> vd: "human" hoặc "rgb_array" nếu cần hiển thị
    return gym.make(env_cfg["id"], **kwargs)                      # -> đối tượng env Gymnasium sẵn sàng reset()/step()


def get_output_dir(cfg: dict[str, Any]) -> Path:
    """Lấy và tự tạo thư mục lưu model và biểu đồ từ khối ``output`` trong YAML.

    :param cfg: Từ điển cấu hình đọc từ ``load_config()``.
    :type cfg: dict
    :return: Đường dẫn thư mục đầu ra đã được tạo sẵn (vd ``.../labs/lab2/outputs/frozenlake_4x4_slippery``).
    :rtype: Path
    """
    rel_dir = cfg.get("output", {}).get("dir", "outputs")         # -> str đường dẫn tương đối tính từ LAB2_ROOT
    out_dir = LAB2_ROOT / rel_dir                                 # -> Path thư mục đích
    out_dir.mkdir(parents=True, exist_ok=True)                    # -> tạo sẵn thư mục nếu chưa tồn tại
    return out_dir                                                # -> Path sẵn sàng lưu model .npy & ảnh .png


def get_model_path(cfg: dict[str, Any]) -> Path:
    """Trả về đường dẫn mặc định của file trọng số ``q_table.npy`` ứng với cấu hình YAML.

    :param cfg: Từ điển cấu hình đọc từ ``load_config()``.
    :type cfg: dict
    :return: Đường dẫn tới file ``q_table.npy`` nằm trong thư mục đầu ra của config.
    :rtype: Path
    """
    return get_output_dir(cfg) / "q_table.npy"                    # -> Path(".../outputs/<run>/q_table.npy")
