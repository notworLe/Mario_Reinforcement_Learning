import argparse
import sys
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pygame

# Cho phép import `config.py` từ thư mục cha `labs/lab2/scripts/`
SCRIPTS_DIR = Path(__file__).resolve().parents[1]                 # -> Path(".../labs/lab2/scripts")
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from config import DEFAULT_CONFIG_PATH, load_config, make_env
from src.config import get_rng, set_seed

ACTION_NAMES = {0: "LEFT", 1: "DOWN", 2: "RIGHT", 3: "UP"}        # -> dict[int, str] tên hướng hành động
TILE_NAMES = {"S": "Start", "F": "Frozen", "H": "Hole", "G": "Goal"}  # -> dict[str, str] ý nghĩa ký hiệu ô

BOARD_SIZE = 512                                                  # -> int: khung bản đồ 512x512 (phóng 2x từ 256x256)
HUD_WIDTH = 360                                                   # -> int: bảng HUD bên phải (tránh che lưới 4x4)
WINDOW_WIDTH = BOARD_SIZE + HUD_WIDTH                             # -> int (= 872 px)
WINDOW_HEIGHT = BOARD_SIZE                                        # -> int (= 512 px)


def classify_movement(prev_state: int, next_state: int, action: int, ncols: int) -> tuple[str, bool]:
    """So sánh hướng hành động đã chọn với bước di chuyển thực tế (nhận diện trượt băng).

    :param prev_state: Trạng thái trước khi thực hiện hành động ``s``.
    :type prev_state: int
    :param next_state: Trạng thái sau khi gọi ``env.step(action)`` (``s'``).
    :type next_state: int
    :param action: Hành động đã chọn (``0``: LEFT, ``1``: DOWN, ``2``: RIGHT, ``3``: UP).
    :type action: int
    :param ncols: Số cột của bản đồ FrozenLake (``4`` cho 4x4, ``8`` cho 8x8).
    :type ncols: int
    :return: Bộ 2 gồm ``(status_text, is_slipped)`` mô tả đúng hướng, đập tường hay bị trượt.
    :rtype: tuple[str, bool]
    """
    r0, c0 = divmod(prev_state, ncols)                            # -> (hàng cũ, cột cũ)
    r1, c1 = divmod(next_state, ncols)                            # -> (hàng mới, cột mới)
    dr, dc = r1 - r0, c1 - c0                                     # -> độ lệch vị trí thực tế

    expected_delta = {0: (0, -1), 1: (1, 0), 2: (0, 1), 3: (-1, 0)}[action]
    actual_dir = {(0, -1): "LEFT", (1, 0): "DOWN", (0, 1): "RIGHT", (-1, 0): "UP"}.get((dr, dc))

    if (dr, dc) == expected_delta:
        return "Dung huong", False
    if (dr, dc) == (0, 0):
        return "Giu nguyen o (dap tuong)", False
    return f"TRUOT! (thuc te: {actual_dir})", True


def draw_board_with_overlay(
    screen: pygame.Surface,
    frame: np.ndarray,
    desc: np.ndarray,
    current_state: int,
    font_cell: pygame.font.Font,
) -> None:
    """Vẽ khung hình FrozenLake phóng to kèm số thứ tự ô ``0..15`` và viền ô hiện tại.

    :param screen: Bề mặt cửa sổ Pygame chính.
    :type screen: pygame.Surface
    :param frame: Mảng ảnh RGB từ ``env.render()`` shape ``(256, 256, 3)``, kiểu ``uint8``.
    :type frame: np.ndarray
    :param desc: Mảng ký tự bản đồ shape ``(nrows, ncols)`` gồm ``S/F/H/G``.
    :type desc: np.ndarray
    :param current_state: Chỉ số trạng thái hiện tại của agent.
    :type current_state: int
    :param font_cell: Font vẽ chỉ số ô ở góc trên trái mỗi ô.
    :type font_cell: pygame.font.Font
    :return: Không trả về giá trị (vẽ trực tiếp lên ``screen``).
    :rtype: None
    """
    raw_surface = pygame.surfarray.make_surface(frame.swapaxes(0, 1))  # -> Surface (256, 256)
    board_surface = pygame.transform.scale(raw_surface, (BOARD_SIZE, BOARD_SIZE))  # -> phóng 2x sắc nét (512, 512)
    screen.blit(board_surface, (0, 0))

    nrows, ncols = desc.shape                                     # -> (4, 4)
    cell_w = BOARD_SIZE // ncols                                  # -> 128 px
    cell_h = BOARD_SIZE // nrows                                  # -> 128 px

    for r in range(nrows):
        for c in range(ncols):
            s = r * ncols + c                                     # -> int mã state 0..15
            tile = desc[r, c]                                     # -> 'S', 'F', 'H', hoặc 'G'
            x0, y0 = c * cell_w, r * cell_h

            # Nhãn nhỏ góc dưới trái mỗi ô (tránh chữ S/G mặc định ở góc trên trái của sprite FrozenLake)
            badge = pygame.Surface((46, 20), pygame.SRCALPHA)
            badge.fill((15, 20, 30, 170))
            screen.blit(badge, (x0 + 4, y0 + cell_h - 24))
            lbl = font_cell.render(f"{s:2d}:{tile}", True, (240, 245, 255))
            screen.blit(lbl, (x0 + 8, y0 + cell_h - 22))

            # Viền vàng nổi bật ô hiện tại của agent
            if s == current_state:
                pygame.draw.rect(screen, (255, 215, 0), (x0 + 2, y0 + 2, cell_w - 4, cell_h - 4), 4)


def draw_hud(screen: pygame.Surface, hud_state: dict[str, Any], fonts: dict[str, pygame.font.Font]) -> None:
    """Vẽ bảng thông tin HUD bên phải hiển thị state, action, reward, slip và phím điều khiển.

    :param screen: Bề mặt cửa sổ Pygame chính.
    :type screen: pygame.Surface
    :param hud_state: Từ điển chứa toàn bộ biến trạng thái hiện tại để hiển thị trên HUD.
    :type hud_state: dict
    :param fonts: Từ điển các font Pygame (``title``, ``body``, ``small``).
    :type fonts: dict[str, pygame.font.Font]
    :return: Không trả về giá trị (vẽ trực tiếp lên phần HUD bên phải của ``screen``).
    :rtype: None
    """
    x_panel = BOARD_SIZE
    pygame.draw.rect(screen, (24, 28, 36), (x_panel, 0, HUD_WIDTH, WINDOW_HEIGHT))
    pygame.draw.line(screen, (60, 70, 90), (x_panel, 0), (x_panel, WINDOW_HEIGHT), 2)

    pad = x_panel + 16
    y = 14

    # 1. Header + Badge policy
    screen.blit(fonts["title"].render("FROZENLAKE-V1 LIVE HUD", True, (245, 248, 255)), (pad, y))
    y += 28
    env_tag = f"Policy: RANDOM | {hud_state['map_name']} | slippery={hud_state['is_slippery']}"
    screen.blit(fonts["small"].render(env_tag, True, (130, 200, 255)), (pad, y))
    y += 24
    pygame.draw.line(screen, (55, 62, 78), (pad, y), (WINDOW_WIDTH - 16, y), 1)
    y += 12

    # 2. Bộ đếm Episode / Step / Kết quả tích lũy
    mode_txt = "PAUSED" if hud_state["paused"] else "RUNNING"
    mode_col = (255, 195, 75) if hud_state["paused"] else (90, 225, 145)
    screen.blit(
        fonts["body"].render(
            f"Ep: {hud_state['episode']} | Step: {hud_state['step']}/{hud_state['max_steps']}",
            True, (235, 240, 248),
        ),
        (pad, y),
    )
    screen.blit(fonts["small"].render(f"[{mode_txt}]", True, mode_col), (WINDOW_WIDTH - 92, y + 2))
    y += 24
    screen.blit(
        fonts["small"].render(
            f"Stats: Win {hud_state['wins']} | Hole {hud_state['holes']} | Trunc {hud_state['truncs']}",
            True, (195, 205, 220),
        ),
        (pad, y),
    )
    y += 20
    screen.blit(
        fonts["small"].render(f"Toc do: {hud_state['fps']:.1f} buoc/giay (UP/DOWN)", True, (165, 175, 195)),
        (pad, y),
    )
    y += 26

    # 3. Thẻ Transition (s, a, r, s')
    card_rect = pygame.Rect(pad - 6, y, HUD_WIDTH - 20, 166)
    pygame.draw.rect(screen, (34, 40, 52), card_rect, border_radius=8)
    pygame.draw.rect(screen, (65, 76, 98), card_rect, 1, border_radius=8)
    y += 10

    screen.blit(fonts["small"].render("TRANSITION (s, a, r, s')", True, (140, 185, 255)), (pad + 2, y))
    y += 22

    if hud_state["action"] is None:
        prev_str = f"State (s)  : {hud_state['state']:2d} {hud_state['state_pos']} [{hud_state['state_tile']}]"
        act_str = "Action (a) : -- (moi reset)"
        next_str = "Next  (s') : --"
        slip_str = "Huong di   : --"
        slip_col = (180, 190, 205)
        prob_str = f"info.prob  : {hud_state['prob']:.4f}"
    else:
        prev_str = f"Prev  (s)  : {hud_state['prev_state']:2d} {hud_state['prev_pos']} [{hud_state['prev_tile']}]"
        act_str = f"Action (a) : {hud_state['action']} - {ACTION_NAMES[hud_state['action']]}"
        next_str = f"Next  (s') : {hud_state['state']:2d} {hud_state['state_pos']} [{hud_state['state_tile']}]"
        slip_str = f"Huong di   : {hud_state['move_status']}"
        slip_col = (255, 170, 90) if hud_state["slipped"] else (130, 225, 165)
        prob_str = f"info.prob  : {hud_state['prob']:.4f}"

    for line, col in (
        (prev_str, (230, 235, 245)),
        (act_str, (255, 225, 120)),
        (next_str, (230, 235, 245)),
        (slip_str, slip_col),
        (prob_str, (175, 185, 205)),
    ):
        screen.blit(fonts["small"].render(line, True, col), (pad + 2, y))
        y += 24

    y += 16

    # 4. Reward & Trạng thái kết thúc
    r_col = (90, 235, 145) if hud_state["reward"] > 0 else (225, 230, 240)
    screen.blit(
        fonts["body"].render(
            f"Reward: {hud_state['reward']:+.1f} | Total: {hud_state['total_reward']:.1f}",
            True, r_col,
        ),
        (pad, y),
    )
    y += 26
    screen.blit(
        fonts["small"].render(
            f"terminated={hud_state['terminated']} | truncated={hud_state['truncated']}",
            True, (190, 200, 215),
        ),
        (pad, y),
    )
    y += 26

    outcome = hud_state["outcome"]
    outcome_colors = {
        "RUNNING": ((45, 58, 78), (200, 220, 250)),
        "GOAL (+1)!": ((30, 115, 65), (235, 255, 240)),
        "HOLE (terminated)": ((140, 42, 48), (255, 235, 235)),
        "TRUNCATED (het buoc)": ((145, 100, 30), (255, 245, 220)),
    }
    bg_c, fg_c = outcome_colors.get(outcome, ((50, 55, 65), (235, 235, 235)))
    banner = pygame.Rect(pad - 6, y, HUD_WIDTH - 20, 34)
    pygame.draw.rect(screen, bg_c, banner, border_radius=6)
    screen.blit(fonts["body"].render(f"Trang thai: {outcome}", True, fg_c), (pad + 4, y + 7))

    # 5. Hướng dẫn phím ở chân HUD
    y_footer = WINDOW_HEIGHT - 56
    pygame.draw.line(screen, (55, 62, 78), (pad, y_footer - 8), (WINDOW_WIDTH - 16, y_footer - 8), 1)
    screen.blit(fonts["small"].render("SPACE: Pause/Tiep | N: Di 1 buoc", True, (150, 160, 180)), (pad, y_footer))
    screen.blit(fonts["small"].render("R: Reset | UP/DOWN: FPS | ESC: Thoat", True, (150, 160, 180)), (pad, y_footer + 20))


def parse_args() -> argparse.Namespace:
    """Đọc tham số dòng lệnh cho demo HUD Random Policy trên FrozenLake.

    :return: Đối tượng ``Namespace`` gồm ``config``, ``fps``, ``seed``, ``episodes`` và ``save_snapshot``.
    :rtype: argparse.Namespace
    """
    parser = argparse.ArgumentParser(description="Render FrozenLake (Random Policy) kèm HUD trực quan.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Đường dẫn file YAML config")
    parser.add_argument("--fps", type=float, default=3.0, help="Số bước chạy mỗi giây (mặc định: 3.0 để dễ nhìn)")
    parser.add_argument("--seed", type=int, default=None, help="Seed cố định (mặc định: ngẫu nhiên mỗi ván)")
    parser.add_argument("--episodes", type=int, default=0, help="Số ván chạy tối đa (0 = chạy mãi tới khi đóng)")
    parser.add_argument("--save-snapshot", default=None, help="Lưu 1 ảnh chụp cửa sổ HUD ra file PNG rồi chạy tiếp")
    return parser.parse_args()


def main() -> None:
    """Mở cửa sổ Pygame hiển thị FrozenLake + HUD thời gian thực cho Random Policy.

    Dùng ``render_mode="rgb_array"`` để lấy khung hình rồi vẽ trực tiếp lên cửa sổ Pygame
    cùng bảng HUD bên phải (state, action, slip, reward, terminated/truncated, thống kê ván).

    :return: Không trả về giá trị.
    :rtype: None
    """
    args = parse_args()                                           # -> Namespace(config, fps, seed, episodes, save_snapshot)
    cfg = load_config(args.config)                                # -> dict cấu hình YAML
    env_cfg = cfg["env"]

    # Dùng rgb_array để tự vẽ khung hình + bảng HUD không bị nhấp nháy
    env = make_env(cfg, render_mode="rgb_array")                  # -> FrozenLake-v1 (frame 256x256x3 uint8)
    desc = env.unwrapped.desc.astype(str)                         # -> ndarray shape (4, 4), <U1
    nrows, ncols = desc.shape                                     # -> (4, 4)
    max_steps = env.spec.max_episode_steps                        # -> int (= 100 cho 4x4)

    set_seed(args.seed)                                           # -> đặt RNG dùng chung ở root/src/config.py
    episode = 1
    wins, holes, truncs = 0, 0, 0

    def reset_episode(ep_idx):
        ep_seed = None if args.seed is None else args.seed + ep_idx
        obs, info = env.reset(seed=ep_seed)
        r, c = divmod(int(obs), ncols)
        tile = desc[r, c]
        return {
            "map_name": env_cfg.get("map_name", f"{nrows}x{ncols}"),
            "is_slippery": env_cfg.get("is_slippery", True),
            "episode": ep_idx,
            "step": 0,
            "max_steps": max_steps,
            "wins": wins,
            "holes": holes,
            "truncs": truncs,
            "fps": max(0.5, float(args.fps)),
            "paused": False,
            "prev_state": int(obs),
            "prev_pos": f"(r={r},c={c})",
            "prev_tile": f"{tile}:{TILE_NAMES[tile]}",
            "state": int(obs),
            "state_pos": f"(r={r},c={c})",
            "state_tile": f"{tile}:{TILE_NAMES[tile]}",
            "action": None,
            "move_status": "--",
            "slipped": False,
            "prob": float(info.get("prob", 1.0)),
            "reward": 0.0,
            "total_reward": 0.0,
            "terminated": False,
            "truncated": False,
            "outcome": "RUNNING",
        }

    pygame.init()
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption(f"FrozenLake-v1 ({env_cfg.get('map_name')}) | Random Policy + HUD")
    fonts = {
        "title": pygame.font.SysFont("consolas", 20, bold=True),
        "body": pygame.font.SysFont("consolas", 16, bold=True),
        "small": pygame.font.SysFont("consolas", 14),
        "cell": pygame.font.SysFont("consolas", 13, bold=True),
    }
    clock = pygame.time.Clock()

    hud = reset_episode(episode)                                  # -> dict trạng thái HUD của ván 1
    last_step_time = time.perf_counter()
    end_hold_until = 0.0                                          # -> mốc giữ màn hình cuối ván để kịp đọc kết quả
    snapshot_saved = False
    running = True

    print(f"=== FrozenLake Random Policy HUD | config: {cfg['_config_path']} ===")
    print(f"Observation: {env.observation_space} | Action: {env.action_space} | Max steps: {max_steps}")
    print("Phim: SPACE (Pause) | N (1 buoc) | R (Reset) | UP/DOWN (FPS) | ESC (Thoat)")

    try:
        while running:
            step_once = False
            now = time.perf_counter()

            # 1. Xử lý sự kiện bàn phím / đóng cửa sổ mượt ở 30 Hz
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_SPACE:
                        hud["paused"] = not hud["paused"]
                    elif event.key == pygame.K_n:
                        hud["paused"] = True
                        step_once = True
                    elif event.key == pygame.K_r:
                        hud = reset_episode(episode)
                        end_hold_until = 0.0
                    elif event.key in (pygame.K_UP, pygame.K_EQUALS, pygame.K_PLUS):
                        hud["fps"] = min(30.0, hud["fps"] + 1.0)
                    elif event.key in (pygame.K_DOWN, pygame.K_MINUS):
                        hud["fps"] = max(0.5, hud["fps"] - 1.0)

            # 2. Reset sang ván mới sau khi giữ màn hình cuối ván 0.9s
            if end_hold_until > 0.0 and now >= end_hold_until:
                end_hold_until = 0.0
                if args.episodes > 0 and episode >= args.episodes:
                    running = False
                    continue
                episode += 1
                hud = reset_episode(episode)
                last_step_time = now

            # 3. Thực hiện 1 bước Random Policy khi đến nhịp FPS (hoặc người dùng nhấn N)
            due_for_step = (not hud["paused"]) and (end_hold_until == 0.0) and ((now - last_step_time) >= 1.0 / hud["fps"])
            if (due_for_step or (step_once and end_hold_until == 0.0)) and running:
                last_step_time = now
                prev_s = hud["state"]
                action = int(get_rng().integers(env.action_space.n))  # -> int ngẫu nhiên ∈ {0, 1, 2, 3} (RNG từ root/src/config.py)
                next_s, reward, terminated, truncated, info = env.step(action)
                next_s = int(next_s)

                r0, c0 = divmod(prev_s, ncols)
                r1, c1 = divmod(next_s, ncols)
                move_status, slipped = classify_movement(prev_s, next_s, action, ncols)

                hud["prev_state"] = prev_s
                hud["prev_pos"] = f"(r={r0},c={c0})"
                hud["prev_tile"] = f"{desc[r0, c0]}:{TILE_NAMES[desc[r0, c0]]}"
                hud["state"] = next_s
                hud["state_pos"] = f"(r={r1},c={c1})"
                hud["state_tile"] = f"{desc[r1, c1]}:{TILE_NAMES[desc[r1, c1]]}"
                hud["action"] = action
                hud["move_status"] = move_status
                hud["slipped"] = slipped
                hud["prob"] = float(info.get("prob", 1.0))
                hud["reward"] = float(reward)
                hud["total_reward"] += float(reward)
                hud["step"] += 1
                hud["terminated"] = bool(terminated)
                hud["truncated"] = bool(truncated)

                if terminated or truncated:
                    if reward > 0:
                        wins += 1
                        hud["outcome"] = "GOAL (+1)!"
                    elif terminated:
                        holes += 1
                        hud["outcome"] = "HOLE (terminated)"
                    else:
                        truncs += 1
                        hud["outcome"] = "TRUNCATED (het buoc)"
                    hud["wins"], hud["holes"], hud["truncs"] = wins, holes, truncs
                    print(
                        f"[Episode {episode}] {hud['outcome']} sau {hud['step']} buoc | "
                        f"s={prev_s} --({ACTION_NAMES[action]})--> s'={next_s} | Reward={hud['total_reward']:.1f}"
                    )
                    end_hold_until = now + (0.05 if args.save_snapshot else 0.9)

            # 4. Render khung hình FrozenLake + bảng HUD lên cửa sổ Pygame
            frame = env.render()                                  # -> ndarray shape (256, 256, 3), uint8
            draw_board_with_overlay(screen, frame, desc, hud["state"], fonts["cell"])
            draw_hud(screen, hud, fonts)
            pygame.display.flip()

            # Chụp ảnh kiểm chứng nếu truyền --save-snapshot (sau ít nhất 1 bước để HUD có đủ transition)
            if args.save_snapshot and (not snapshot_saved) and hud["step"] >= 1:
                snap_path = Path(args.save_snapshot)
                snap_path.parent.mkdir(parents=True, exist_ok=True)
                pygame.image.save(screen, str(snap_path))
                snapshot_saved = True

            clock.tick(30)                                        # -> giữ vòng lặp UI mượt 30 Hz
    finally:
        env.close()
        pygame.quit()


if __name__ == "__main__":
    main()
