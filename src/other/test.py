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
        print("期待条件: float値2つとMSE配列を返し、区間・各候補のMSEが一致、入力画像を保持")
        print(f"期待出力: {expected}")
        print(f"期待する最良候補: {targetDepth}m、そのMSEは許容誤差1e-4以内で0")
        # 5候補の生成中央画素は、Gaussianの式から独立に求めた固定期待値。
        expectedPixels = np.array([
            1.0001851980454657, 1.0011579098027854, 1.0046376702720943,
            1.0186473152595836, 1.1208086804222452,
        ])
        expectedMSE = (expectedPixels - center) ** 2
        print(f"期待するMSEResult: {expectedMSE}")
        try:
            # 【グリッドサーチ実行】実装モジュールのgridSearchをここで直接呼ぶ。
            # 上で作ったsmallAIFImageとsmallStackを使い、中央(y=1, x=1)を評価する。
            # 戻り値は近側深度、遠側深度、候補順のMSE配列の3つ。
            optNear, optFar, MSEResult = _gridSearchModule.gridSearch(
                smallAIFImage, smallStack, y=1, x=1,
                maxKernelSize=3, near=1.0, far=5.0, SamplingNum=5,
            )
            actual = (optNear, optFar)
            print(f"実際のMSEResult: {MSEResult}")
            # 【各深度のMSE確認】関数と同じ候補順で、戻り値のMSEを一覧表示する。
            depthSamples = np.linspace(1.0, 5.0, 5)
            assert isinstance(MSEResult, np.ndarray) and MSEResult.shape == (5,)
            assert np.issubdtype(MSEResult.dtype, np.floating)
            assert np.all(np.isfinite(MSEResult)) and np.all(MSEResult >= 0.0)
            print("深度[m] | MSE | ここまでの最良候補[m]")
            for index, (depth, mse) in enumerate(zip(depthSamples, MSEResult)):
                bestIndex = int(np.argmin(MSEResult[:index + 1]))
                print(f"{depth:.1f} | {mse:.12g} | {depthSamples[bestIndex]:.1f}")
            bestIndex = int(np.argmin(MSEResult))
            bestDepth = float(depthSamples[bestIndex])
            bestMSE = float(MSEResult[bestIndex])
            print(f"実際の出力: {actual}")
            # 異なる入力、全候補の評価、既知の最良候補と返却区間を確認する。
            assert not np.array_equal(smallAIFImage, smallStack.img[0])
            np.testing.assert_allclose(MSEResult, expectedMSE, rtol=0.0, atol=1e-4)
            print(f"中央画素(1, 1)の最良候補深度: {bestDepth}m、gridSearchの返却区間: {actual}")
            assert bestDepth == targetDepth
            np.testing.assert_allclose(bestMSE, 0.0, rtol=0.0, atol=1e-4)
            assert np.all(np.delete(MSEResult, bestIndex) > bestMSE)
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

if __name__ == "__main__":
    # 追加確認: 指定した撮影条件で9×9のぼかしカーネル行列を生成・表示する。
    # np.arrangeではなくnp.arangeを使用する。深度0を避け、1〜9mを行優先で並べる。
    depthMap = np.arange(1, 10, dtype=float).reshape(3, 3)
    # 画像値は行列の生成には使わないが、正常な(1, 1, 3, 3)形式の画像を用意する。
    focalStack = _gridSearchModule.FocalStack(
        img=np.arange(1, 10, dtype=float).reshape(1, 1, 3, 3),
        focusDistance=np.array([2.0], dtype=float),
        focalLength=1.0,
        apertureDiameter=2.0,
        pixelSize=0.25,
    )
    print("\n[追加確認] makeGaussianFullKernelの9×9行列")
    print(f"入力focalStack.img（shape={focalStack.img.shape}）:\n{focalStack.img}")
    print(f"focusDistance={focalStack.focusDistance}, focalLength={focalStack.focalLength}, "
          f"apertureDiameter={focalStack.apertureDiameter}, pixelSize={focalStack.pixelSize}")
    print(f"入力depthMap（shape={depthMap.shape}、単位m）:\n{depthMap}")
    print("局所ガウスカーネルサイズ: 3×3（デフォルト17×17は変更しない）")
    print("実行コード: gaussianFullKernel = makeGaussianFullKernel(depthMap, focalStack, maxKernelSize=3)")

    # 実際の関数へ直接入力し、出力値を書き換えずに表示する。
    gaussianFullKernel = _gridSearchModule.makeGaussianFullKernel(depthMap, focalStack, maxKernelSize=3)
    print(f"出力gaussianFullKernel（shape={gaussianFullKernel.shape}）:")
    print("行・列の画素順: (0,0), (0,1), (0,2), (1,0), (1,1), (1,2), (2,0), (2,1), (2,2)［y,x］")
    # 表示設定だけを一時変更し、9×9の全要素を省略せずに表示する。
    with np.printoptions(threshold=np.inf, linewidth=180, precision=10, suppress=True):
        print(gaussianFullKernel)
    assert gaussianFullKernel.shape == (9, 9)
    print("shape確認: 合格（数値は上の行列を参照）")
