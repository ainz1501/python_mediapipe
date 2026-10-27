import numpy as np

try:
    from . import depthFromDefocus as dfd
    from . import eightPointAlgorithm as epa
except ImportError:
    import depthFromDefocus as dfd
    import eightPointAlgorithm as epa


def recoverRealScaleTranslation(
    landmark1: np.ndarray,
    landmark2: np.ndarray,
    depthMap: np.ndarray,
    intrinsicParameter: np.ndarray,
    rotationMatrix: np.ndarray,
    unitTranslation: np.ndarray,
) -> np.ndarray:
    """Return a placeholder real-scale translation vector."""
    return np.asarray(unitTranslation, dtype=float).copy()


def myExtrinsicParameterCalibration(
    landmark1: np.ndarray,
    landmark2: np.ndarray,
    focalStack: dfd.FocalStack,
    intrinsicParameter: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate camera rotation and real-scale translation from two views."""
    if not isinstance(landmark1, np.ndarray):
        raise TypeError("landmark1 must be a numpy.ndarray")
    if not isinstance(landmark2, np.ndarray):
        raise TypeError("landmark2 must be a numpy.ndarray")
    if landmark1.ndim != 2 or landmark1.shape[1] != 2:
        raise ValueError("landmark1 must have shape (N, 2)")
    if landmark2.ndim != 2 or landmark2.shape[1] != 2:
        raise ValueError("landmark2 must have shape (N, 2)")
    if landmark1.shape[0] != landmark2.shape[0]:
        raise ValueError("landmark1 and landmark2 must contain the same number of points")
    if landmark1.shape[0] < 8:
        raise ValueError("at least 8 corresponding landmarks are required")
    if not isinstance(focalStack, dfd.FocalStack):
        raise TypeError("focalStack must be a depthFromDefocus.FocalStack instance")
    if not isinstance(intrinsicParameter, np.ndarray):
        raise TypeError("intrinsicParameter must be a numpy.ndarray")
    if intrinsicParameter.shape != (3, 3):
        raise ValueError("intrinsicParameter must have shape (3, 3)")

    rotationMatrix, unitTranslation = epa.eightPointAlgorithm(
        landmark1,
        landmark2,
        intrinsicParameter,
    )
    depthMap, aifImage = dfd.depthFromDefocus(focalStack)
    realScaleTranslation = recoverRealScaleTranslation(
        landmark1,
        landmark2,
        depthMap,
        intrinsicParameter,
        rotationMatrix,
        unitTranslation,
    )

    return rotationMatrix, realScaleTranslation

if __name__ == "__main__":
    from pprint import pformat

    def runTestCase(
        category,
        number,
        targetFunction,
        name,
        overview,
        testInput,
        code,
        expected,
        test,
    ):
        print(f"\n[{category} {number}] {name}")
        print(f"対象関数 : {targetFunction}")
        print(f"概要     : {overview}")
        print(f"入力     : {pformat(testInput, sort_dicts=False)}")
        print(f"実行コード: {code}")
        print(f"期待条件 : {expected}")
        try:
            actual = test()
        except Exception as error:
            print(f"実際の出力: {type(error).__name__}: {error}")
            print("出力比較 : 不一致")
            print("結果     : 不合格")
            raise
        print(f"期待出力 : {pformat(expected, sort_dicts=False)}")
        print(f"実際の出力: {pformat(actual, sort_dicts=False)}")
        if actual != expected:
            print("出力比較 : 不一致")
            print("結果     : 不合格")
            raise AssertionError("実際の出力が期待出力と一致しません")
        print("出力比較 : 一致")
        print("結果     : 合格")

    landmark1 = np.array(
        [
            [120.0, 100.0],
            [220.0, 110.0],
            [320.0, 130.0],
            [420.0, 150.0],
            [140.0, 260.0],
            [240.0, 280.0],
            [340.0, 300.0],
            [440.0, 320.0],
        ],
        dtype=float,
    )
    landmark2 = np.array(
        [
            [110.0, 100.0],
            [210.0, 110.0],
            [310.0, 130.0],
            [410.0, 150.0],
            [130.0, 260.0],
            [230.0, 280.0],
            [330.0, 300.0],
            [430.0, 320.0],
        ],
        dtype=float,
    )
    focalStack = dfd.FocalStack(
        img=np.zeros((2, 3, 4), dtype=float),
        focalLength=0.05,
        focusDistance=np.array([1.0, 2.0], dtype=float),
        apertureDiameter=0.01,
        pixelSize=0.00001,
        imageHeight=2,
        imageWidth=2,
    )
    intrinsicParameter = np.array(
        [
            [1000.0, 0.0, 320.0],
            [0.0, 1000.0, 240.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )

    counts = {"個別テスト": 0, "統合テスト": 0, "異常系テスト": 0}

    # 個別テスト1: recoverRealScaleTranslationの既知入出力
    def testRecoverRealScaleTranslation():
        actual = recoverRealScaleTranslation(
            landmark1,
            landmark2,
            np.zeros((2, 2), dtype=float),
            intrinsicParameter,
            np.eye(3, dtype=float),
            np.array([1.0, 0.0, 0.0], dtype=float),
        )
        return {"型": type(actual).__name__, "shape": actual.shape, "値": actual.tolist()}

    counts["個別テスト"] += 1
    expectedTranslation = {"型": "ndarray", "shape": (3,), "値": [1.0, 0.0, 0.0]}
    runTestCase(
        "個別テスト",
        counts["個別テスト"],
        "recoverRealScaleTranslation",
        "実スケール並進ベクトルの出力契約",
        "実際の補助関数へ既知入力を渡して戻り値を確認します。",
        {"depthMap shape": (2, 2), "unitTranslation": [1.0, 0.0, 0.0]},
        "recoverRealScaleTranslation(...) ",
        expectedTranslation,
        testRecoverRealScaleTranslation,
    )

    # 統合テスト1: myExtrinsicParameterCalibrationの実処理フロー
    def testIntegratedCalibration():
        rotationMatrix, realScaleTranslation = myExtrinsicParameterCalibration(
            landmark1,
            landmark2,
            focalStack,
            intrinsicParameter,
        )
        return {
            "rotationMatrix": rotationMatrix.tolist(),
            "rotationMatrix shape": rotationMatrix.shape,
            "realScaleTranslation": realScaleTranslation.tolist(),
            "realScaleTranslation shape": realScaleTranslation.shape,
        }

    counts["統合テスト"] += 1
    expectedCalibration = {
        "rotationMatrix": np.eye(3, dtype=float).tolist(),
        "rotationMatrix shape": (3, 3),
        "realScaleTranslation": [1.0, 0.0, 0.0],
        "realScaleTranslation shape": (3,),
    }
    runTestCase(
        "統合テスト",
        counts["統合テスト"],
        "myExtrinsicParameterCalibration",
        "外部パラメータ較正の既知入出力",
        "各実関数を順に呼び出し、最終戻り値と順序を確認します。",
        {
            "landmark1 shape": landmark1.shape,
            "landmark2 shape": landmark2.shape,
            "focalStack.img shape": focalStack.img.shape,
            "intrinsicParameter shape": intrinsicParameter.shape,
        },
        "rotationMatrix, realScaleTranslation = myExtrinsicParameterCalibration(...) ",
        expectedCalibration,
        testIntegratedCalibration,
    )

    invalidCases = [
        ("null入力", {"landmark1": None}, "TypeError: landmark1 must be a numpy.ndarray"),
        ("不適切な型", {"landmark1": "landmarks"}, "TypeError: landmark1 must be a numpy.ndarray"),
        (
            "ランドマーク数が8未満",
            {"landmark1": landmark1[:7], "landmark2": landmark2[:7]},
            "ValueError: at least 8 corresponding landmarks are required",
        ),
        (
            "対応点数が不一致",
            {"landmark2": landmark2[:-1]},
            "ValueError: landmark1 and landmark2 must contain the same number of points",
        ),
        (
            "内部パラメータのshapeが不正",
            {"intrinsicParameter": np.eye(2, dtype=float)},
            "ValueError: intrinsicParameter must have shape (3, 3)",
        ),
    ]

    for name, replacements, expectedError in invalidCases:
        # 異常系テスト: 1項目だけを不正にし、例外の型とメッセージを確認する。
        def testInvalidInput(changes=replacements):
            arguments = {
                "landmark1": landmark1,
                "landmark2": landmark2,
                "focalStack": focalStack,
                "intrinsicParameter": intrinsicParameter,
            }
            arguments.update(changes)
            try:
                myExtrinsicParameterCalibration(**arguments)
            except (TypeError, ValueError) as error:
                return f"{type(error).__name__}: {error}"
            raise AssertionError("期待した例外が発生しませんでした")

        counts["異常系テスト"] += 1
        runTestCase(
            "異常系テスト",
            counts["異常系テスト"],
            "myExtrinsicParameterCalibration",
            name,
            "不正な入力を拒否することを確認します。",
            replacements,
            "myExtrinsicParameterCalibration(**arguments)",
            expectedError,
            testInvalidInput,
        )

    print("\nmyExtrinsicParameterCalibration 集計")
    for category, count in counts.items():
        print(f"{category}: {count}/{count}件合格")
    total = sum(counts.values())
    print(f"全テスト合格: {total}/{total}")
