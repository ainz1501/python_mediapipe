import sys as _gridSearchSys
from pathlib import Path as _GridSearchPath

_gridSearchSys.path.insert(0, str(_GridSearchPath(__file__).resolve().parents[2]))
from src.modules import depthFromDefocus as _gridSearchModule

import numpy as np


GOAL_MSE = 0.01
EPOCH = 40
NEAR_DEPTH = 0.1
FAR_DEPTH = 10.0
DEPTH_SAMPLING_NUM = 100
GOLDEN_SECTION_MAX_ITERATION = 100
GOLDEN_SECTION_TOLERANCE = 0.01
POWER_ITERATION_TIMES = 100
FISTA_INITIAL_ITERATION_TIMES = 200
FISTA_ITERATION_MAGNIFICATION = 1.05


class FocalStack:
    def __init__(
        self,
        img: np.ndarray,
        focalLength: float,
        focusDistance: np.ndarray,
        apertureDiameter: float,
        pixelSize: float,
        imageHeight: int,
        imageWidth: int,
    ) -> None:
        if not isinstance(img, np.ndarray):
            raise TypeError("img must be np.ndarray")
        if img.ndim != 3:
            raise ValueError("img must have shape (K, C, HW)")
        if not isinstance(focalLength, float):
            raise TypeError("focalLength must be float")
        if not isinstance(focusDistance, np.ndarray):
            raise TypeError("focusDistance must be np.ndarray")
        if focusDistance.ndim != 1:
            raise ValueError("focusDistance must have shape (K,)")
        if not isinstance(apertureDiameter, float):
            raise TypeError("apertureDiameter must be float")
        if not isinstance(pixelSize, float):
            raise TypeError("pixelSize must be float")

        self.img = img.astype(float, copy=False)
        self.focalLength = focalLength
        self.focusDistance = focusDistance.astype(float, copy=False)
        self.apertureDiameter = apertureDiameter
        self.pixelSize = pixelSize
        self.imageHeight = imageHeight
        self.imageWidth = imageWidth
        self.allImg = self.makeAllImage()

    def makeAllImage(self) -> np.ndarray:
        allImage = np.empty((self.img.shape[1], 0), dtype=float)
        for i in range(self.img.shape[0]):
            allImage = np.concatenate((allImage, self.img[i]), axis=1)
        return allImage


def initAIFImage(focalStack: FocalStack) -> np.ndarray:
    """Return a placeholder initial all-in-focus image."""
    if not isinstance(focalStack, FocalStack):
        raise TypeError("focalStack must be FocalStack")
    return np.array(focalStack.img[0], dtype=float, copy=True)


def alternatingMinimization(
    initialAIFImage: np.ndarray,
    focalStack: FocalStack,
) -> tuple[np.ndarray, np.ndarray]:
    """Return placeholder optimized depth map and all-in-focus image."""
    if not isinstance(initialAIFImage, np.ndarray):
        raise TypeError("initialAIFImage must be np.ndarray")
    if not isinstance(focalStack, FocalStack):
        raise TypeError("focalStack must be FocalStack")

    depthMap = np.zeros((focalStack.imageHeight, focalStack.imageWidth), dtype=float)
    AIFImage = np.array(initialAIFImage, dtype=float, copy=True)
    return depthMap, AIFImage


def depthFromDefocus(
    focalStack: FocalStack,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate a depth map and all-in-focus image from a focal stack."""
    if not isinstance(focalStack, FocalStack):
        raise TypeError("focalStack must be FocalStack")

    initialAIFImage = initAIFImage(focalStack)
    depthMap, AIFImage = alternatingMinimization(initialAIFImage, focalStack)
    return depthMap, AIFImage


if __name__ == "__main__":
    validFocalStack = FocalStack(
        img=np.zeros((2, 3, 4), dtype=float),
        focalLength=0.05,
        focusDistance=np.array([1.0, 2.0], dtype=float),
        apertureDiameter=0.01,
        pixelSize=0.00001,
        imageHeight=2,
        imageWidth=2,
    )

    testDepthMap, testAIFImage = depthFromDefocus(validFocalStack)
    assert isinstance(testDepthMap, np.ndarray)
    assert isinstance(testAIFImage, np.ndarray)
    assert testDepthMap.shape == (2, 2)
    assert testAIFImage.shape == (3, 4)

    invalidFocalStacks = [
        None,
        np.zeros((2, 3, 4), dtype=float),
        "focalStack",
        1,
        1.0,
        [],
        {},
    ]
    for invalidFocalStack in invalidFocalStacks:
        try:
            depthFromDefocus(invalidFocalStack)
        except TypeError:
            pass
        else:
            raise AssertionError("depthFromDefocus must reject invalid focalStack type")


if __name__ == "__main__":
    # 今回は3×3・1チャネル・焦点スタック1枚で、実関数を直接呼び出す。
    # 鮮明な輝点画像と、独立に計算したボケ画像を比較する。
    # 【入力作成①：AIFImage】3×3の鮮明画像を作成し、中央(1, 1)だけ9にする。
    smallAIFImage = np.zeros((1, 3, 3), dtype=float)
    smallAIFImage[0, 1, 1] = 9.0
    beforeAIF = smallAIFImage.copy()

    # [個別テスト 1] gridSearch: 最小MSEが先頭候補の場合。
    # [個別テスト 2] gridSearch: 最小MSEが内部候補の場合。
    # [個別テスト 3] gridSearch: 最小MSEが末尾候補の場合。
    # 合焦距離6m、焦点距離1m、開口径30m、画素サイズ0.25m/pixel。
    # 候補深度1,2,3,4,5mのsigmaは60,24,12,6,2.4。全候補で通常のGaussianとなる。
    # 以下は9倍した正規化3×3カーネルの角・辺・中央の固定期待値。
    # a=exp(-1/(2*sigma**2))として、9*[a*a,a,1]/(1+2*a)**2から算出。
    smallCases = (
        ("先頭候補が最小", 1.0, (0.9999074074076055, 1.0000462930810274, 1.0001851980454657), (1.0, 2.0)),
        ("内部候補が最小", 3.0, (0.9976851882869852, 1.001155394144991, 1.0046376702720943), (2.0, 4.0)),
        ("末尾候補が最小", 5.0, (0.9421783884983551, 1.0276194413960837, 1.1208086804222452), (4.0, 5.0)),
    )
    smallPassed = 0
    for number, (name, targetDepth, intensities, expected) in enumerate(smallCases, start=1):
        print(f"\n[個別テスト {number}] {name}")
        print("対象関数: gridSearch")
        print("概要: 3×3画像・3×3カーネル・焦点スタック1枚で返却区間を確認する")
        # 【入力作成②：focalStackの画像】各ケースの固定画素値で3×3のボケ画像を作る。
        # AIFImageとは異なる画像を、1枚・1チャネルのshape (1, 1, 3, 3)で用意する。
        corner, edge, center = intensities
        smallStackImages = np.zeros((1, 1, 3, 3), dtype=float)
        smallStackImages[0, 0] = np.array([
            [corner, edge, corner], [edge, center, edge], [corner, edge, corner],
        ])
        beforeStack = smallStackImages.copy()
        # 【入力作成③：focalStack】ボケ画像と撮影時の光学パラメータをまとめる。
        # gridSearchの第2引数には、このsmallStackをそのまま渡す。
        smallStack = _gridSearchModule.FocalStack(
            img=smallStackImages,
            focalLength=1.0,
            focusDistance=np.array([6.0], dtype=float),
            apertureDiameter=30.0,
            pixelSize=0.25,
        )
        print(f"入力: AIFImage (shape={smallAIFImage.shape}, dtype={smallAIFImage.dtype})\n{smallAIFImage}")
        print(f"focalStack.img (shape={smallStack.img.shape}, dtype={smallStack.img.dtype})\n{smallStack.img}")
        print(f"focalLength={smallStack.focalLength}, focusDistance={smallStack.focusDistance}, apertureDiameter=30.0, pixelSize=0.25")
        print("y=1, x=1, maxKernelSize=3, near=1.0, far=5.0, SamplingNum=5")
        print("実行したコード: gridSearch(smallAIFImage, smallStack, y=1, x=1, maxKernelSize=3, near=1.0, far=5.0, SamplingNum=5)")
        print("期待条件: Python floatの2要素tuple、期待区間と一致、入力画像を保持")
        print(f"期待出力: {expected}")
        print(f"期待する最良候補: {targetDepth}m、そのMSEは許容誤差1e-4以内で0")
        observed = []

        def observeSearch(frame, event, argument):
            # 実関数のMSE返却時に読むだけ。入力・戻り値・ローカル変数は変更しない。
            if (event == "return" and frame.f_code is _gridSearchModule.calcMSE.__code__
                    and frame.f_back is not None
                    and frame.f_back.f_code is _gridSearchModule.gridSearch.__code__):
                depth = float(frame.f_back.f_locals["depth"])
                generated = frame.f_locals["blurStack"].copy()
                observed.append((depth, argument))
                bestDepth, bestMSE = min(observed, key=lambda item: item[1])
                print(f"候補深度={depth:.1f}m | 生成画素={generated.tolist()} "
                      f"| 観測画素={frame.f_locals['allImg'].tolist()} | MSE={argument:.12g} "
                      f"| 現在の最良候補={bestDepth:.1f}m (MSE={bestMSE:.12g})")
            return observeSearch

        # 実際の探索中の計算を読み取り専用で表示し、終了後は元のトレースへ戻す。
        previousTrace = _gridSearchSys.gettrace()
        try:
            try:
                _gridSearchSys.settrace(observeSearch)
                # 【グリッドサーチ実行】実装モジュールのgridSearchをここで直接呼ぶ。
                # 上で作ったsmallAIFImageとsmallStackを使い、中央(y=1, x=1)を評価する。
                # 深度候補は1～5mの5点。actualは最良候補の前後の区間(optNear, optFar)。
                actual = _gridSearchModule.gridSearch(
                    smallAIFImage, smallStack, y=1, x=1,
                    maxKernelSize=3, near=1.0, far=5.0, SamplingNum=5,
                )
            finally:
                _gridSearchSys.settrace(previousTrace)
            print(f"実際の出力: {actual}")
            # 異なる入力、全候補の評価、既知の最良候補と返却区間を確認する。
            assert not np.array_equal(smallAIFImage, smallStack.img[0])
            assert [item[0] for item in observed] == [1.0, 2.0, 3.0, 4.0, 5.0]
            bestDepth, bestMSE = min(observed, key=lambda item: item[1])
            print(f"中央画素(1, 1)の最良候補深度: {bestDepth}m、gridSearchの返却区間: {actual}")
            assert bestDepth == targetDepth
            np.testing.assert_allclose(bestMSE, 0.0, rtol=0.0, atol=1e-4)
            assert all(mse > bestMSE for depth, mse in observed if depth != targetDepth)
            assert type(actual) is tuple and len(actual) == 2
            assert all(type(value) is float for value in actual)
            np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-4)
            np.testing.assert_array_equal(smallAIFImage, beforeAIF)
            np.testing.assert_array_equal(smallStack.img, beforeStack)
        except Exception:
            print("期待出力との比較: 不一致\n結果: 不合格")
            print(f"個別テスト: {smallPassed}/3件合格（以降は未実行）")
            print("統合テスト: 0/0件合格\n異常系テスト: 0/0件合格")
            print(f"全体: {smallPassed}/3件合格")
            raise
        smallPassed += 1
        print("期待出力との比較: 一致\n結果: 合格")
    print(f"\n個別テスト: {smallPassed}/3件合格")
    print("統合テスト: 0/0件合格\n異常系テスト: 0/0件合格")
    print(f"全体: {smallPassed}/3件合格")
