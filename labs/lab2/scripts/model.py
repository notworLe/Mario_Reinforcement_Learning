from __future__ import annotations

from pathlib import Path

import numpy as np


class QTable:
    """Mô hình bảng giá trị hành động ``Q(s, a)`` cho bài toán RL rời rạc (Tabular RL).

    Trong Tabular RL, ma trận ``Q`` đóng vai trò là **Model (trọng số đã học)** —
    được cập nhật ở giai đoạn ``train.py``, lưu ra đĩa dưới dạng ``q_table.npy``,
    rồi nạp lại ở giai đoạn ``eval.py`` và ``inference.py``.

    :ivar Q: Ma trận 2D kích thước ``(|S|, |A|)`` kiểu ``float64`` lưu ước lượng ``Q(s, a)``.
    :vartype Q: np.ndarray
    """

    def __init__(self, p_intStateCount: int, p_intActionCount: int) -> None:
        """Khởi tạo bảng Q toàn số ``0.0``.

        :param p_intStateCount: Tổng số trạng thái ``|S|`` (vd ``16`` cho FrozenLake 4x4).
        :type p_intStateCount: int
        :param p_intActionCount: Tổng số hành động ``|A|`` (vd ``4``: Left, Down, Right, Up).
        :type p_intActionCount: int
        """
        # OUT: self.Q là mảng 2D shape (|S|, |A|) = (16, 4), dtype float64, khởi tạo toàn 0.0
        self.Q = np.zeros((p_intStateCount, p_intActionCount), dtype=np.float64)

    def __getitem__(self, key: int | tuple[int, int]) -> np.ndarray | float:
        """Cho phép đọc trực tiếp ``q_table[s]`` hoặc ``q_table[s, a]`` mà không cần gõ ``.Q``.

        :param key: Chỉ số hàng ``s`` hoặc cặp ``(s, a)``.
        :type key: int | tuple[int, int]
        :return: Hàng ``(4,)`` kiểu ``np.ndarray`` hoặc giá trị ô ``Q[s, a]``.
        :rtype: np.ndarray | float
        """
        return self.Q[key]

    def __setitem__(self, key: int | tuple[int, int], value: float | np.ndarray) -> None:
        """Cho phép gán trực tiếp ``q_table[s, a] = ...`` mà không cần gõ ``.Q``.

        :param key: Chỉ số hàng ``s`` hoặc cặp ``(s, a)``.
        :type key: int | tuple[int, int]
        :param value: Giá trị mới cần ghi vào bảng ``self.Q``.
        :type value: float | np.ndarray
        :return: Không trả về giá trị.
        :rtype: None
        """
        self.Q[key] = value

    def best_action(self, state: int) -> int:
        """Trả về hành động tối ưu (greedy) tại một trạng thái.

        :param state: Chỉ số trạng thái hiện tại ``s`` (``0 .. |S|-1``).
        :type state: int
        :return: Chỉ số hành động có giá trị ``Q(state, a)`` lớn nhất (``0 .. |A|-1``).
        :rtype: int
        """
        # OUT: int ∈ {0, 1, 2, 3} — chỉ số action có Q lớn nhất tại hàng `state` (vd: Q[14] -> 1)
        return int(np.argmax(self.Q[state]))

    def max_value(self, state: int) -> float:
        """Trả về giá trị lớn nhất ``max_a Q(state, a)`` tại một trạng thái.

        :param state: Chỉ số trạng thái ``s`` cần tra cứu.
        :type state: int
        :return: Giá trị ``max_a Q(state, a)`` kiểu ``float``.
        :rtype: float
        """
        # OUT: float — giá trị max_a Q(state, a) (vd: sau train slippery, Q[14] -> 0.9297)
        return float(np.max(self.Q[state]))

    def update(self, state: int, action: int, td_target: float, alpha: float) -> None:
        """Cập nhật tại chỗ (in-place) một ô ``Q[state, action]`` theo sai số TD.

        :param state: Trạng thái hiện tại ``s``.
        :type state: int
        :param action: Hành động đã thực hiện ``a``.
        :type action: int
        :param td_target: Mục tiêu TD (vd ``r + gamma * max_a' Q(s', a')`` với Q-learning).
        :type td_target: float
        :param alpha: Tốc độ học ``alpha`` (learning rate, thường trong ``(0, 1]``).
        :type alpha: float
        :return: Không trả về giá trị (cập nhật trực tiếp vào ``self.Q``).
        :rtype: None
        """
        td_error = td_target - self.Q[state, action]              # -> float: sai số TD = mục tiêu - ước lượng hiện tại
        self.Q[state, action] += alpha * td_error                 # -> float64 mới ghi đè vào self.Q[state, action]

    def save(self, path: str | Path) -> Path:
        """Lưu ma trận trọng số ``self.Q`` ra file nhị phân NumPy (``.npy``).

        :param path: Đường dẫn file đích (vd ``.../outputs/frozenlake_4x4_slippery/q_table.npy``).
        :type path: str | Path
        :return: Đường dẫn file ``.npy`` đã lưu.
        :rtype: Path
        """
        path = Path(path)                                         # -> Path tới file .npy
        path.parent.mkdir(parents=True, exist_ok=True)            # -> đảm bảo thư mục cha tồn tại
        np.save(path, self.Q)                                     # -> ghi mảng (16, 4) float64 ra đĩa (~640 bytes)
        return path                                               # -> Path file trọng số đã lưu

    @classmethod
    def load(cls, path: str | Path) -> QTable:
        """Nạp lại bảng ``QTable`` đã huấn luyện từ file ``.npy``.

        :param path: Đường dẫn tới file ``q_table.npy`` đã lưu từ bước ``train.py``.
        :type path: str | Path
        :return: Đối tượng ``QTable`` chứa ma trận trọng số đã nạp.
        :rtype: QTable
        """
        q_matrix = np.load(Path(path)).astype(np.float64, copy=False)  # -> ndarray shape (16, 4), float64
        table = cls(q_matrix.shape[0], q_matrix.shape[1])         # -> QTable rỗng đúng kích thước (|S|, |A|)
        table.Q = q_matrix                                        # -> nạp trọng số đã train vào model
        return table                                              # -> QTable sẵn sàng cho eval.py / inference.py
