import numpy as np

DEFAULT_SEED = 248                                                # -> int: hạt giống mặc định dùng chung toàn repo
RNG = np.random.default_rng(DEFAULT_SEED)                         # -> np.random.Generator dùng chung toàn cục


def get_rng() -> np.random.Generator:
    """Lấy bộ sinh số ngẫu nhiên ``RNG`` dùng chung hiện tại của toàn repo.

    :return: Đối tượng ``np.random.Generator`` hiện hành (luôn cập nhật theo lần gọi ``set_seed()`` gần nhất).
    :rtype: np.random.Generator

    Ví dụ::

        rng = get_rng()
        val = rng.random()          # -> float trong [0.0, 1.0)
        act = int(rng.integers(4))  # -> int ∈ {0, 1, 2, 3}
    """
    return RNG                                                    # -> np.random.Generator


def set_seed(seed: int | None = DEFAULT_SEED) -> np.random.Generator:
    """Đặt lại hạt giống cho bộ sinh số ngẫu nhiên ``RNG`` dùng chung của toàn repo.

    :param seed: Hạt giống ngẫu nhiên (``int`` để tái lập kết quả giống hệt nhau, ``None`` để chạy ngẫu nhiên).
    :type seed: int | None
    :return: Đối tượng ``np.random.Generator`` mới sau khi đã đặt lại seed.
    :rtype: np.random.Generator

    Ví dụ::

        set_seed(248)               # -> cố định lại toàn bộ chuỗi ngẫu nhiên dùng chung
        set_seed(None)              # -> chạy ngẫu nhiên hoàn toàn mỗi lần mở script
    """
    global RNG
    RNG = np.random.default_rng(seed)                             # -> tạo lại Generator mới gắn vào biến toàn cục RNG
    return RNG                                                    # -> np.random.Generator
