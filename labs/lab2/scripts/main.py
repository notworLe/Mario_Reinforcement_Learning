import argparse

from config import DEFAULT_CONFIG_PATH
from phase1 import run_phase1


def run_phase2() -> None:
    """Khung chờ cho **Phase 2 (Bài 2 — SARSA & So sánh Q-learning vs SARSA)**.

    :return: ``None`` (chưa triển khai).
    :rtype: None
    """
    print("============================================================")
    print("[PHASE 2 - CHUA TRIEN KHAI] Bai 2: SARSA & So sanh Q-learning vs SARSA")
    print("Ke hoach: xem labs/lab2/docs/PHASES.md")
    print("============================================================")


def run_phase3() -> None:
    """Khung chờ cho **Phase 3 (Phần C — 5 câu phân tích & Báo cáo tổng hợp)**.

    :return: ``None`` (chưa triển khai).
    :rtype: None
    """
    print("============================================================")
    print("[PHASE 3 - CHUA TRIEN KHAI] Phan C: 5 cau phan tich & FINAL_REPORT.md")
    print("Ke hoach: xem labs/lab2/docs/PHASES.md")
    print("============================================================")


def parse_args() -> argparse.Namespace:
    """Đọc tham số dòng lệnh cho điểm chạy trung tâm Lab 2 (``main.py``).

    :return: Đối tượng ``Namespace`` gồm ``phase``, ``config``, ``no_plot`` và ``verbose``.
    :rtype: argparse.Namespace
    """
    parser = argparse.ArgumentParser(description="Chạy Lab 2 (FrozenLake) theo từng Phase.")
    parser.add_argument(
        "--phase",
        choices=("1", "2", "3", "all"),
        default="1",
        help="Chọn phase cần chạy: 1 (Bài 1 Q-learning), 2 (Bài 2 SARSA), 3 (Phần C), hoặc all (mặc định: 1)",
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Đường dẫn file YAML config")
    parser.add_argument("--no-plot", action="store_true", help="Bỏ qua bước xuất ảnh biểu đồ PNG")
    parser.add_argument("--verbose", action="store_true", help="In chi tiết đầy đủ từng bảng (mặc định in log gọn)")
    return parser.parse_args()


def main() -> None:
    """Điều phối chạy Lab 2 theo ``--phase`` đã chọn.

    :return: Không trả về giá trị.
    :rtype: None
    """
    args = parse_args()                                           # -> Namespace(phase, config, no_plot, verbose)

    if args.phase in ("1", "all"):
        run_phase1(
            config_path=args.config,
            save_plots=not args.no_plot,
            verbose=args.verbose,
        )
    if args.phase in ("2", "all"):
        run_phase2()
    if args.phase in ("3", "all"):
        run_phase3()


if __name__ == "__main__":
    main()
