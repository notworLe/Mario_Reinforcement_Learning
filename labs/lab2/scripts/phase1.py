from pathlib import Path
from typing import Any

from config import DEFAULT_CONFIG_PATH, load_config
from eval import run_eval
from inference import run_inference
from train import run_train


def run_phase1(
    config_path: str | Path | None = None,
    save_plots: bool = True,
    verbose: bool = False,
) -> dict[str, Any]:
    """Chạy trọn gói **Phase 1 (Bài 1 — Q-learning trên FrozenLake)** và in log tóm tắt nhanh.

    Luồng thực thi: ``load_config`` -> ``run_train`` (lưu ``q_table.npy`` + 2 ảnh train)
    -> ``run_eval`` (chấm Random vs Greedy + 1 ảnh eval) -> ``run_inference`` (1 ván mẫu).

    :param config_path: Đường dẫn file YAML config; nếu ``None`` dùng ``DEFAULT_CONFIG_PATH``.
    :type config_path: str | Path | None
    :param save_plots: Nếu ``True`` xuất đủ 3 biểu đồ PNG vào ``cfg["output"]["dir"]``.
    :type save_plots: bool
    :param verbose: Nếu ``True`` in thêm chi tiết từng bảng ở mỗi khâu (mặc định ``False`` để log gọn).
    :type verbose: bool
    :return: Từ điển tổng hợp kết quả gồm ``config``, ``train``, ``eval`` và ``inference``.
    :rtype: dict
    """
    cfg = load_config(config_path or DEFAULT_CONFIG_PATH)         # -> dict config YAML
    env_cfg = cfg["env"]
    tr = cfg["train"]

    print("============================================================")
    print("PHASE 1 — Bai 1: Q-learning tren FrozenLake")
    print(
        f"Config : {cfg['_config_path']}\n"
        f"Env    : {env_cfg['id']} (map={env_cfg.get('map_name')}, slippery={env_cfg.get('is_slippery')})\n"
        f"Train  : ep={tr['episodes']}, alpha={tr['alpha']}, gamma={tr['gamma']}, "
        f"eps={tr['eps_start']}->{tr['eps_min']} (decay={tr['eps_decay']}), seed={cfg['seed']}"
    )
    print("------------------------------------------------------------")

    # 1) Train + lưu checkpoint q_table.npy + vẽ 2 biểu đồ huấn luyện
    train_res = run_train(cfg, save_plots=save_plots, verbose=verbose)   # -> dict kết quả train
    first_h, last_h = train_res["history"][0], train_res["history"][-1]

    # 2) Eval định lượng Random vs Greedy từ checkpoint q_table.npy + vẽ eval_comparison.png
    eval_res = run_eval(
        cfg, model_path=train_res["model_path"], save_plots=save_plots, verbose=verbose,
    )                                                             # -> dict kết quả eval
    r_ev, g_ev = eval_res["random_eval"], eval_res["greedy_eval"]

    # 3) Inference nhanh 1 ván mẫu từ checkpoint q_table.npy
    inf_list = run_inference(
        cfg, model_path=train_res["model_path"], episodes=1, verbose=verbose,
    )                                                             # -> list[dict] (1 ván mẫu)
    sample = inf_list[0]

    # Log tóm tắt nhanh để đọc kết quả Phase 1 trong vài giây
    print(
        f"[Train]     Win {first_h['win_rate']:.1f}% -> {last_h['win_rate']:.1f}% | "
        f"max|dQ| {first_h['max_delta_q']:.4f} -> {last_h['max_delta_q']:.4f} | "
        f"Time: {train_res['elapsed']:.2f}s"
    )
    print(
        f"[Eval]      ({g_ev['episodes']} ep, seed={eval_res['eval_seed']}) "
        f"Random: {r_ev['win_rate']:.1f}% vs Q-learning: {g_ev['win_rate']:.1f}% "
        f"(Hole {g_ev['hole_rate']:.1f}%, Trunc {g_ev['trunc_rate']:.1f}%, "
        f"Steps {g_ev['avg_steps_all']:.1f}/{g_ev['avg_steps_win']:.1f})"
    )
    print(
        f"[Inference] Van mau (seed={sample['seed']}): "
        f"{sample['outcome']} sau {sample['steps']} buoc | Reward: {sample['total_reward']:.1f}"
    )
    print(f"[Model]     {train_res['model_path']}")

    all_plots = list(train_res["plots"])
    if eval_res["plot_path"] is not None:
        all_plots.append(eval_res["plot_path"])
    if all_plots:
        print(f"[Plots]     {len(all_plots)} anh PNG -> {all_plots[0].parent}")
    print("============================================================")

    return {                                                      # -> dict kết quả đầy đủ của Phase 1
        "config": cfg,
        "train": train_res,
        "eval": eval_res,
        "inference": sample,
    }
