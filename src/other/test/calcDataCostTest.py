import sys
from pathlib import Path
from pprint import pformat

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.modules.depthFromDefocus import (
    FocalStack,
    calcDataCost,
    calcPixelGradientStrength,
    calcGaussianWeightedSharpness,
)


if __name__ == "__main__":
    counts = {"個別テスト": 0, "統合テスト": 0, "異常系テスト": 0}

    def makeStack(images):
        # 実際のクラスへ画像と正常な光学値を渡し、関数へ入力するインスタンスを作る。
        return FocalStack(
            img=images,
            focalLength=0.05,
            focusDistance=np.array([1.0, 2.0][:images.shape[0]]),
            apertureDiameter=0.01,
            pixelSize=0.000005,
        )

    def describe(value):
        # 入力と出力の全要素を共通の形式で表示する。
        if isinstance(value, FocalStack):
            return {key: describe(item) for key, item in vars(value).items()}
        if isinstance(value, np.ndarray):
            return {"型": "ndarray", "shape": value.shape,
                    "要素の型": str(value.dtype), "値": value.tolist()}
        return value

    def runTestCase(category, target, name, overview, inputs, code, expected, execute):
        # 実関数を実行し、期待値と実際の値を同じ形式で比較する。不合格時は停止する。
        counts[category] += 1
        print(f"\n[{category} {counts[category]}] {name}")
        print(f"対象関数 : {target}")
        print(f"概要     : {overview}")
        print(f"入力     : {pformat(inputs, sort_dicts=False)}")
        print(f"実行コード: {code}")
        print(f"期待条件 : actual == {pformat(expected, sort_dicts=False)}")
        print(f"期待出力 : {pformat(expected, sort_dicts=False)}")
        try:
            actual = execute()
            print(f"実際の出力: {pformat(actual, sort_dicts=False)}")
            if actual != expected:
                print("出力比較 : 不一致")
                raise AssertionError("実際の出力が期待値と一致しません")
        except Exception as error:
            print(f"例外     : {type(error).__name__}: {error}")
            print("結果     : 不合格")
            raise
        print("出力比較 : 一致")
        print("結果     : 合格")

    images = np.array([
        [[[0.0, 51.0, 255.0], [102.0, 153.0, 204.0]],
         [[255.0, 204.0, 153.0], [102.0, 51.0, 0.0]]],
        [[[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]],
         [[70.0, 80.0, 90.0], [100.0, 110.0, 120.0]]],
    ])
    stack = makeStack(images)

    # 個別テスト1: calcPixelGradientStrength()の5要素の戻り値を検証する。
    normalizedImage = np.zeros((1, 2, 3), dtype=float)
    expectedMatrix = {
        "型": "ndarray", "shape": (2, 3), "要素の型": "float64",
        "値": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
    }
    def testGradientOutputs():
        # ゼロ画像を直接渡し、指数変換前の中間値と出力の制限を確認する。
        outputs = calcPixelGradientStrength(normalizedImage)
        assert isinstance(outputs, tuple) and len(outputs) == 5
        for value in outputs:
            assert isinstance(value, np.ndarray)
            assert np.issubdtype(value.dtype, np.floating)
            assert np.all(np.isfinite(value))
        assert np.all((outputs[0] > 0.0) & (outputs[0] <= 1.0))
        for intermediate in outputs[1:]:
            np.testing.assert_allclose(intermediate, 0.0, rtol=0.0, atol=1e-4)
        return {"戻り値数": len(outputs), "shape": [value.shape for value in outputs],
                "S": outputs[1].tolist(), "型・有限性・指数変換値域": True}

    runTestCase(
        "個別テスト", "calcPixelGradientStrength", "勾配関数の5要素の戻り値",
        "ゼロ画像を実関数へ渡し、戻り値数・shapeとSを確認します。",
        describe(normalizedImage), "calcPixelGradientStrength(normalizedImage)",
        {"戻り値数": 5, "shape": [(2, 3), (2, 3), (1, 2, 3), (1, 2, 3), (1, 2, 3)],
         "S": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], "型・有限性・指数変換値域": True},
        testGradientOutputs,
    )

    # 個別テスト2: calcGaussianWeightedSharpness()へ指数変換済み値を渡す。
    pixelGradientStrength = np.array([[1.0, 0.5, 0.25], [0.75, 0.5, 1.0]])
    runTestCase(
        "個別テスト", "calcGaussianWeightedSharpness", "重み仮置き段階のGaussian集約出力",
        "指数変換済みの値を実際の集約関数へ渡し、既知のゼロ出力を比較します。",
        describe(pixelGradientStrength), "calcGaussianWeightedSharpness(pixelGradientStrength)",
        expectedMatrix, lambda: describe(calcGaussianWeightedSharpness(pixelGradientStrength)),
    )

    # 個別テスト3: calcDataCost()へ1枚の既知画像を直接渡す。
    singleStack = makeStack(np.array([[[[0.0, 255.0], [51.0, 204.0]]]]))
    runTestCase(
        "個別テスト", "calcDataCost", "1枚の画像のデータコスト",
        "実際の呼び出し先を通した(K,H,W)の出力を比較します。",
        describe(singleStack), "calcDataCost(singleStack)",
        {"型": "ndarray", "shape": (1, 2, 2), "要素の型": "float64",
         "値": [[[0.0, 0.0], [0.0, 0.0]]]},
        lambda: describe(calcDataCost(singleStack)),
    )

    # 統合テスト1: calcDataCost()から勾配計算と重み生成仮置きのGaussian集約へ処理を渡す。
    def testIntegratedFlow():
        # 配列を返す実関数へ入力し、入力保持、有限性、既知出力を確認する。
        original = stack.img.copy()
        output = calcDataCost(stack)
        np.testing.assert_array_equal(stack.img, original)
        assert np.all(np.isfinite(output))
        return {"コスト": describe(output), "入力変更なし": True}

    runTestCase(
        "統合テスト", "calcDataCost", "複数画像・複数チャネル・長方形画像",
        "2枚の2チャネル画像を入力し、仮置き集約結果の格納と入力保持を確認します。",
        describe(stack), "calcDataCost(stack)",
        {"コスト": {"型": "ndarray", "shape": (2, 2, 3), "要素の型": "float64",
                    "値": [[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                           [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]},
         "入力変更なし": True},
        testIntegratedFlow,
    )

    # 異常系テスト1〜2: Noneと代表的な不正型を直接渡す。
    # 異常系テスト3〜9: 正常なインスタンスのimgだけを不正値へ置き換えて渡す。
    invalidCases = [
        ("None入力", None, None, "TypeError: focalStackにNoneは指定できません"),
        ("不適切なstr型", "stack", None, "TypeError: focalStackはFocalStack型である必要があります"),
        ("4次元でない画像", None, np.zeros((2, 2, 3)),
         "ValueError: focalStack.imgは(K, C, H, W)の形状である必要があります"),
        ("画像枚数0", None, np.empty((0, 2, 2, 3)),
         "ValueError: 焦点スタックには1枚以上の画像が必要です"),
        ("チャネル数0", None, np.empty((2, 0, 2, 3)),
         "ValueError: 画像枚数、チャネル数、高さ、幅はすべて1以上である必要があります"),
        ("高さ0", None, np.empty((2, 2, 0, 3)),
         "ValueError: 画像枚数、チャネル数、高さ、幅はすべて1以上である必要があります"),
        ("幅0", None, np.empty((2, 2, 2, 0)),
         "ValueError: 画像枚数、チャネル数、高さ、幅はすべて1以上である必要があります"),
        ("画素値が0未満", None, np.array([[[[-1.0]]], [[[1.0]]]]),
         "ValueError: 画像の画素値は0以上255以下である必要があります"),
        ("画素値が255超過", None, np.array([[[[256.0]]], [[[1.0]]]]),
         "ValueError: 画像の画素値は0以上255以下である必要があります"),
    ]
    for name, value, invalidImages, expected in invalidCases:
        # FocalStack自身の入力チェックで止めず、calcDataCost()の検証へ直接入力する。
        if invalidImages is not None:
            value = makeStack(images.copy())
            value.img = invalidImages

        def testInvalidInput(argument=value):
            try:
                calcDataCost(argument)
            except (TypeError, ValueError) as error:
                return f"{type(error).__name__}: {error}"
            raise AssertionError("期待した例外が発生しませんでした")

        runTestCase(
            "異常系テスト", "calcDataCost", name,
            "実関数へ不正な入力を渡し、例外の型と日本語メッセージを比較します。",
            describe(value), "calcDataCost(value)", expected, testInvalidInput,
        )

    print("\ncalcDataCost 集計")
    for category, count in counts.items():
        print(f"{category}: {count}/{count}件合格")
    total = sum(counts.values())
    print(f"全テスト合格: {total}/{total}")
