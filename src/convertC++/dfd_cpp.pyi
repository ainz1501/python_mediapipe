"""dfd_cpp拡張モジュールの補完・型チェック用の宣言。"""

import numpy as np
import numpy.typing as npt


def makeGaussianWeight(mu: float) -> npt.NDArray[np.float64]: ...
