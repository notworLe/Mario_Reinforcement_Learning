import argparse
from collections import defaultdict
from dataclasses import dataclass
import math
from pathlib import Path
import time

import gymnasium as gym
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

# Khoảng cắt hợp lý cho 4 chiều state của CartPole-v1:
# x: [-2.4, 2.4] (biên thua), v: [-3.0, 3.0] (cắt ±inf),
# angle: [-0.2095, 0.2095] (±12°), omega: [-3.0, 3.0] (cắt ±inf).
DEFAULT_BOUNDS: tuple[tuple[float, float], ...] = (
    (-2.4, 2.4),
    (-3.0, 3.0),
    (-0.2095, 0.2095),
    (-3.0, 3.0),
)
DEFAULT_BINS: tuple[int, int, int, int] = (10, 10, 10, 10)


class StateDiscretizer:
    """Rời rạc hóa vector trạng thái liên tục 4 chiều của CartPole-v1 thành mã số nguyên."""

    def __init__(
        self,
        bins: tuple[int, int, int, int] = DEFAULT_BINS,
        bounds: tuple[tuple[float, float], ...] = DEFAULT_BOUNDS,
    ) -> None:
        if len(bins) != len(bounds):
            raise ValueError("Số chiều của bins và bounds phải bằng nhau.")
        self.bins = tuple(int(b) for b in bins)
        self.bounds = tuple((float(lo), float(hi)) for lo, hi in bounds)

        # Lưu các vạch chia nội bộ (n_bin - 1 điểm) để dễ kiểm tra/giải thích
        self.edges = [
            np.linspace(lo, hi, n_bin + 1)[1:-1]
            for (lo, hi), n_bin in zip(self.bounds, self.bins)
        ]

        # Tính sẵn hệ số scale & stride để encode nhanh gấp ~10x trong vòng lặp lấy mẫu lớn
        self._lows = tuple(lo for lo, _ in self.bounds)
        self._scales = tuple(n_bin / (hi - lo) for (lo, hi), n_bin in zip(self.bounds, self.bins))
        self._max_idx = tuple(n_bin - 1 for n_bin in self.bins)

        strides: list[int] = [1] * len(self.bins)
        for i in range(len(self.bins) - 2, -1, -1):
            strides[i] = strides[i + 1] * self.bins[i + 1]
        self._strides = tuple(strides)

        self.n_states = int(np.prod(self.bins))
        # Mã riêng dành cho trạng thái kết thúc (terminated) để DP gán V(terminal) = 0
        self.terminal_state = self.n_states

    def encode_tuple(self, obs: np.ndarray) -> tuple[int, ...]:
        """Chuyển observation liên tục thành bộ 4 chỉ số bin (b0, b1, b2, b3)."""
        out: list[int] = []
        for i in range(len(self.bins)):
            idx = math.floor((float(obs[i]) - self._lows[i]) * self._scales[i])
            if idx < 0:
                idx = 0
            elif idx > self._max_idx[i]:
                idx = self._max_idx[i]
            out.append(idx)
        return tuple(out)

    def encode(self, obs: np.ndarray) -> int:
        """Chuyển observation liên tục thành 1 state_id duy nhất trong [0, n_states - 1]."""
        state_id = 0
        for i in range(len(self.bins)):
            idx = math.floor((float(obs[i]) - self._lows[i]) * self._scales[i])
            if idx < 0:
                idx = 0
            elif idx > self._max_idx[i]:
                idx = self._max_idx[i]
            state_id += idx * self._strides[i]
        return state_id

    def decode(self, state_id: int) -> tuple[int, ...]:
        """Đổi ngược state_id về bộ 4 chỉ số bin (dùng để kiểm tra/debug)."""
        if state_id == self.terminal_state:
            return (-1, -1, -1, -1)
        return tuple(int(i) for i in np.unravel_index(state_id, self.bins))


@dataclass
class EmpiricalMDP:
    """Mô hình MDP ước lượng từ dữ liệu mẫu: (S rời rạc, A, P_hat, R_hat)."""

    discretizer: StateDiscretizer
    n_actions: int
    P: dict[tuple[int, int], dict[int, float]]
    R: dict[tuple[int, int], float]
    sa_count: dict[tuple[int, int], int]
    num_episodes: int
    total_transitions: int
    build_time_sec: float

    @property
    def n_states(self) -> int:
        return self.discretizer.n_states

    @property
    def terminal_state(self) -> int:
        return self.discretizer.terminal_state

    def validate(self) -> dict[str, float]:
        """Kiểm tra tính hợp lệ của bảng xác suất P_hat và tính các chỉ số thống kê."""
        for (s, a), next_probs in self.P.items():
            prob_sum = sum(next_probs.values())
            if abs(prob_sum - 1.0) > 1e-9:
                raise AssertionError(
                    f"Tổng xác suất tại (s={s}, a={a}) bằng {prob_sum} != 1.0"
                )

        visited_states = {s for s, _ in self.sa_count}
        visited_sa = len(self.sa_count)
        total_sa = self.n_states * self.n_actions
        counts = np.array(list(self.sa_count.values()), dtype=np.float64)
        branching = np.array([len(v) for v in self.P.values()], dtype=np.float64)

        return {
            "n_states": float(self.n_states),
            "visited_states": float(len(visited_states)),
            "state_coverage_pct": 100.0 * len(visited_states) / self.n_states,
            "visited_sa": float(visited_sa),
            "sa_coverage_pct": 100.0 * visited_sa / total_sa,
            "total_transitions": float(self.total_transitions),
            "avg_samples_per_sa": float(np.mean(counts)) if len(counts) else 0.0,
            "median_samples_per_sa": float(np.median(counts)) if len(counts) else 0.0,
            "pct_sa_low_samples": float(100.0 * np.mean(counts < 5)) if len(counts) else 0.0,
            "avg_branching": float(np.mean(branching)) if len(branching) else 0.0,
            "build_time_sec": self.build_time_sec,
        }


def _snapshot_mdp(
    discretizer: StateDiscretizer,
    n_actions: int,
    sa_count: dict[tuple[int, int], int],
    sas_count: dict[tuple[int, int], dict[int, int]],
    sa_reward_sum: dict[tuple[int, int], float],
    num_episodes: int,
    total_transitions: int,
    elapsed: float,
) -> EmpiricalMDP:
    """Chuyển 3 bảng đếm thành EmpiricalMDP (P_hat, R_hat)."""
    P: dict[tuple[int, int], dict[int, float]] = {}
    R: dict[tuple[int, int], float] = {}
    for key, total in sa_count.items():
        P[key] = {s_next: cnt / total for s_next, cnt in sas_count[key].items()}
        R[key] = sa_reward_sum[key] / total

    return EmpiricalMDP(
        discretizer=discretizer,
        n_actions=n_actions,
        P=P,
        R=R,
        sa_count=dict(sa_count),
        num_episodes=num_episodes,
        total_transitions=total_transitions,
        build_time_sec=elapsed,
    )


def build_empirical_mdp(
    bins: tuple[int, int, int, int] = DEFAULT_BINS,
    bounds: tuple[tuple[float, float], ...] = DEFAULT_BOUNDS,
    num_episodes: int = 10_000,
    seed: int = 42,
    checkpoints: list[int] | None = None,
) -> EmpiricalMDP | dict[int, EmpiricalMDP]:
    """Thu thập transitions (s, a, r, s') trên CartPole-v1 và ước lượng P_hat, R_hat.

    Nếu truyền `checkpoints` (vd [500, 2000, 10000]), trả về dict {ep: EmpiricalMDP} trong 1 lần chạy.
    """
    t0 = time.perf_counter()
    discretizer = StateDiscretizer(bins=bins, bounds=bounds)
    env = gym.make("CartPole-v1")
    rng = np.random.default_rng(seed)
    n_actions = int(env.action_space.n)

    sa_count: dict[tuple[int, int], int] = defaultdict(int)
    sas_count: dict[tuple[int, int], dict[int, int]] = defaultdict(lambda: defaultdict(int))
    sa_reward_sum: dict[tuple[int, int], float] = defaultdict(float)

    target_episodes = max(checkpoints) if checkpoints else num_episodes
    checkpoint_set = set(checkpoints) if checkpoints else set()
    snapshots: dict[int, EmpiricalMDP] = {}

    total_transitions = 0
    encode = discretizer.encode
    terminal_state = discretizer.terminal_state

    for ep in range(1, target_episodes + 1):
        obs, _ = env.reset(seed=seed) if ep == 1 else env.reset()
        s = encode(obs)

        while True:
            a = int(rng.integers(0, n_actions))
            next_obs, reward, terminated, truncated, _ = env.step(a)

            # Trạng thái thất bại (terminated) ánh xạ về terminal_state để DP gán V = 0
            s_next = terminal_state if terminated else encode(next_obs)

            key = (s, a)
            sa_count[key] += 1
            sas_count[key][s_next] += 1
            sa_reward_sum[key] += float(reward)
            total_transitions += 1

            if terminated or truncated:
                break
            s = s_next

        if ep in checkpoint_set:
            snapshots[ep] = _snapshot_mdp(
                discretizer=discretizer,
                n_actions=n_actions,
                sa_count=sa_count,
                sas_count=sas_count,
                sa_reward_sum=sa_reward_sum,
                num_episodes=ep,
                total_transitions=total_transitions,
                elapsed=time.perf_counter() - t0,
            )

    env.close()

    if checkpoints:
        return snapshots

    return _snapshot_mdp(
        discretizer=discretizer,
        n_actions=n_actions,
        sa_count=sa_count,
        sas_count=sas_count,
        sa_reward_sum=sa_reward_sum,
        num_episodes=num_episodes,
        total_transitions=total_transitions,
        elapsed=time.perf_counter() - t0,
    )


def compute_model_l1_error(
    model_a: EmpiricalMDP,
    model_ref: EmpiricalMDP,
    min_ref_count: int = 20,
) -> float:
    """Tính sai số L1 trung bình giữa P_hat của model_a và model chuẩn model_ref trên các (s, a) chung."""
    errors: list[float] = []
    for key, ref_probs in model_ref.P.items():
        if model_ref.sa_count.get(key, 0) < min_ref_count:
            continue
        if key not in model_a.P:
            continue
        a_probs = model_a.P[key]
        all_next = set(ref_probs) | set(a_probs)
        l1 = sum(abs(a_probs.get(sn, 0.0) - ref_probs.get(sn, 0.0)) for sn in all_next)
        errors.append(l1)
    return float(np.mean(errors)) if errors else float("nan")


def run_phase2_experiments(output_plot: Path, seed: int = 42, show: bool = False) -> None:
    """Chạy 2 thí nghiệm kiểm chứng cho Mục 4.2 (số bins) và Mục 4.3 (số samples)."""
    print("\n=== THÍ NGHIỆM A: ẢNH HƯỞNG SỐ BINS (cố định 5,000 episodes) ===", flush=True)
    bin_configs = [4, 6, 8, 10, 15]
    bin_results: list[dict[str, float]] = []

    for b in bin_configs:
        mdp = build_empirical_mdp(bins=(b, b, b, b), num_episodes=5_000, seed=seed)
        assert isinstance(mdp, EmpiricalMDP)
        stats = mdp.validate()
        stats["bins_per_dim"] = float(b)
        bin_results.append(stats)
        print(
            f"bins={b:>2}^4={int(stats['n_states']):>6} | "
            f"visited_s={int(stats['visited_states']):>4} ({stats['state_coverage_pct']:>5.2f}%) | "
            f"avg_cnt/(s,a)={stats['avg_samples_per_sa']:>6.2f} | "
            f"sa<5={stats['pct_sa_low_samples']:>5.1f}% | "
            f"branch={stats['avg_branching']:.2f} | "
            f"time={stats['build_time_sec']:.2f}s",
            flush=True,
        )

    print("\n=== THÍ NGHIỆM B: ẢNH HƯỞNG SỐ EPISODES / SAMPLES (cố định bins=10^4) ===", flush=True)
    # Mô hình tham chiếu lớn (40,000 episodes, seed tách biệt) để đo sai số ước lượng P_hat
    ref_mdp = build_empirical_mdp(bins=DEFAULT_BINS, num_episodes=40_000, seed=seed + 100_000)
    assert isinstance(ref_mdp, EmpiricalMDP)
    ref_mdp.validate()

    ep_configs = [500, 2_000, 5_000, 10_000, 20_000, 40_000]
    snapshots = build_empirical_mdp(bins=DEFAULT_BINS, seed=seed, checkpoints=ep_configs)
    assert isinstance(snapshots, dict)

    sample_results: list[dict[str, float]] = []
    for n_ep in ep_configs:
        mdp = snapshots[n_ep]
        stats = mdp.validate()
        stats["episodes"] = float(n_ep)
        stats["l1_error"] = compute_model_l1_error(mdp, ref_mdp, min_ref_count=20)
        sample_results.append(stats)
        print(
            f"episodes={n_ep:>6} | transitions={int(stats['total_transitions']):>7} | "
            f"visited_s={int(stats['visited_states']):>4} ({stats['state_coverage_pct']:>5.2f}%) | "
            f"avg_cnt/(s,a)={stats['avg_samples_per_sa']:>6.2f} | "
            f"L1_err={stats['l1_error']:.3f} | "
            f"time={stats['build_time_sec']:.2f}s",
            flush=True,
        )

    # Vẽ biểu đồ 2 khung phân tích trực quan cho Phase 2
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    # Khung 1: Trade-off số bins vs Độ phủ & Mật độ mẫu
    x_bins = [int(r["bins_per_dim"]) for r in bin_results]
    cov_bins = [r["state_coverage_pct"] for r in bin_results]
    avg_cnt_bins = [r["avg_samples_per_sa"] for r in bin_results]

    ax1.plot(x_bins, cov_bins, "o-", color="#4C78A8", linewidth=2, label="State Coverage (%)")
    ax1.set_title("Mục 4.2: Trade-off số Bins (5,000 episodes)")
    ax1.set_xlabel("Số bins mỗi chiều (tổng states = bins^4)")
    ax1.set_ylabel("State Coverage (%)", color="#4C78A8")
    ax1.grid(True, linestyle=":", alpha=0.6)

    ax1_r = ax1.twinx()
    ax1_r.plot(x_bins, avg_cnt_bins, "s--", color="#E45756", linewidth=2, label="Avg samples / (s, a)")
    ax1_r.set_ylabel("Số mẫu trung bình / (s, a)", color="#E45756")

    # Khung 2: Số samples vs Sai số ước lượng P_hat (L1 error) & Số state đã thăm
    x_trans = [r["total_transitions"] / 1_000.0 for r in sample_results]
    l1_errs = [r["l1_error"] for r in sample_results]
    visited_s = [r["visited_states"] for r in sample_results]

    ax2.plot(x_trans, l1_errs, "o-", color="#F58518", linewidth=2, label="Sai số L1 của P_hat")
    ax2.set_title("Mục 4.3: Số Samples vs Độ chính xác P_hat (bins=10^4)")
    ax2.set_xlabel("Tổng số transitions thu thập (nghìn mẫu)")
    ax2.set_ylabel("Sai số L1 trung bình của P_hat", color="#F58518")
    ax2.grid(True, linestyle=":", alpha=0.6)

    ax2_r = ax2.twinx()
    ax2_r.plot(x_trans, visited_s, "s--", color="#54A24B", linewidth=2, label="Số state đã thăm")
    ax2_r.set_ylabel("Số state đã thăm (trên 10,000)", color="#54A24B")

    fig.tight_layout()
    output_plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_plot, dpi=150)
    print(f"\nĐã lưu biểu đồ phân tích Phase 2 tại: {output_plot}", flush=True)

    if show and matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Lab 1 Phase 2: Rời rạc hóa trạng thái & xây dựng Model-Based MDP cho CartPole-v1"
    )
    parser.add_argument("--bins", type=int, default=10, help="Số bins cho mỗi chiều (mặc định 10 -> 10,000 states)")
    parser.add_argument("--episodes", type=int, default=10_000, help="Số episode thu thập mẫu")
    parser.add_argument("--seed", type=int, default=42, help="Seed cố định để tái lập")
    parser.add_argument(
        "--experiment",
        action="store_true",
        help="Chạy thêm thí nghiệm so sánh số bins (4.2) và số samples (4.3) + xuất biểu đồ",
    )
    parser.add_argument("--no-show", action="store_true", help="Không mở cửa sổ biểu đồ")
    args = parser.parse_args()

    bins_tuple = (args.bins, args.bins, args.bins, args.bins)
    mdp = build_empirical_mdp(bins=bins_tuple, num_episodes=args.episodes, seed=args.seed)
    assert isinstance(mdp, EmpiricalMDP)
    stats = mdp.validate()

    print(
        f"=== Model-Based MDP CartPole-v1 (bins={bins_tuple}, episodes={args.episodes}, seed={args.seed}) ===",
        flush=True,
    )
    print(f"Tổng số state lý thuyết : {int(stats['n_states']):,} (+ 1 terminal_state = {mdp.terminal_state})")
    print(f"Số transitions thu thập : {int(stats['total_transitions']):,}")
    print(f"State đã thăm           : {int(stats['visited_states']):,} ({stats['state_coverage_pct']:.2f}%)")
    print(f"Cặp (s, a) đã thăm      : {int(stats['visited_sa']):,} ({stats['sa_coverage_pct']:.2f}%)")
    print(f"Số mẫu TB / cặp (s, a)  : {stats['avg_samples_per_sa']:.2f} (trung vị: {stats['median_samples_per_sa']:.1f})")
    print(f"Tỷ lệ (s, a) < 5 mẫu    : {stats['pct_sa_low_samples']:.1f}%")
    print(f"Số s' TB mỗi (s, a)     : {stats['avg_branching']:.2f}")
    print(f"Thời gian xây dựng      : {stats['build_time_sec']:.2f}s")
    print("Kiểm tra tổng xác suất P_hat = 1.0: PASS")

    # In minh họa 3 cặp (s, a) xuất hiện nhiều nhất trong bảng P_hat và R_hat
    top_sa = sorted(mdp.sa_count.items(), key=lambda item: item[1], reverse=True)[:3]
    print("\n--- Minh họa 3 cặp (s, a) phổ biến nhất trong bảng P_hat & R_hat ---", flush=True)
    for (s, a), cnt in top_sa:
        bin_idx = mdp.discretizer.decode(s)
        top_next = sorted(mdp.P[(s, a)].items(), key=lambda x: x[1], reverse=True)[:4]
        probs_str = ", ".join(
            f"{'TERM' if sn == mdp.terminal_state else sn}: {p:.3f}" for sn, p in top_next
        )
        print(
            f"  (s={s}, bin={bin_idx}, a={a}) | count={cnt} | "
            f"R_hat={mdp.R[(s, a)]:.2f} | P_hat -> {{{probs_str}}}"
        )

    if args.experiment:
        output_dir = Path(__file__).resolve().parent.parent / "outputs"
        output_dir.mkdir(parents=True, exist_ok=True)
        plot_path = output_dir / "mdp_phase2_analysis.png"
        run_phase2_experiments(output_plot=plot_path, seed=args.seed, show=not args.no_show)


if __name__ == "__main__":
    main()
