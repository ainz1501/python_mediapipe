from pathlib import Path
import sys

# Python拡張モジュールを保存したディレクトリを検索先へ追加する。
moduleDirectory = Path(__file__).resolve().parents[1] / "convertC++"
sys.path.insert(0, str(moduleDirectory))

import dfd_cpp


if __name__ == "__main__":
    # C++でGaussian重みを計算し、行列として表示する。
    gaussianWeight = dfd_cpp._makeGaussianWeight(mu=0.5)
    print(gaussianWeight)
