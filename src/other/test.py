import sys as _gridSearchSys
from pathlib import Path as _GridSearchPath

_gridSearchSys.path.insert(0, str(_GridSearchPath(__file__).resolve().parents[2]))
from src.modules import depthFromDefocus as _gridSearchModule

import sys
from pathlib import Path

import numpy as np
import math

# このファイルを直接実行しても、プロジェクトの実装をimportできるようにする。
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.modules.depthFromDefocus import makeGaussianBlurKernel

# 錯乱円の実直径bを、手計算用の単純な値で確認する（長さの単位はm）。
depth = 4.0
focusDistance = 2.0
focalLength = 1.0
apertureDiameter = 2.0

b = apertureDiameter * abs(depth - focusDistance) / depth * focalLength / (focusDistance - focalLength)

print("\n錯乱円の実直径bの計算")
print(f"depth={depth}, focusDistance={focusDistance}, focalLength={focalLength}, apertureDiameter={apertureDiameter}")
print(f"b = {b} m")

# b=1.0 mを半径2pixelに換算し、閾値2で通常のGaussian計算へ進める。
pixelSize = 0.25


if __name__ == "__main__":
    # 形状 (H=2, W=2, C=3) の配列を作成
    # 10の位: 画素の位置(1〜4), 1の位: 色(1=R, 2=G, 3=B)
    hwc = np.array([
        [[11, 12, 13], [21, 22, 23]],  # 1行目: 画素1(RGB), 画素2(RGB)
        [[31, 32, 33], [41, 42, 43]]   # 2行目: 画素3(RGB), 画素4(RGB)
    ])

    # 1. transpose で (C, H, W) に変換
    chw_transpose = np.transpose(hwc, (2, 0, 1))

    # 2. reshape で (C, H, W) に変換（比較用）
    chw_reshape = hwc.reshape(3, 2, 2)

    print("--- transpose の結果 ---")
    print(chw_transpose)

    print("\n--- reshape の結果 ---")
    print(chw_reshape)



