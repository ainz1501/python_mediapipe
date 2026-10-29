import sys
from pathlib import Path
from pprint import pformat

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.modules.depthFromDefocus import (
    FocalStack,
    SMOOTHNESS_WEIGHT,
    calcDataCost,
    determineLabelsByAlphaExpansion,
    initAIFImage,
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

    def assertExpected(actual, expected):
        # 型・構造は一致を確認し、浮動小数点の値だけを共通の絶対誤差で比較する。
        if isinstance(expected, dict):
            assert isinstance(actual, dict) and actual.keys() == expected.keys()
            for key in expected:
                assertExpected(actual[key], expected[key])
        elif (isinstance(expected, list)
              and all(isinstance(item, (float, list)) for item in expected)
              and np.asarray(expected).dtype.kind == "f"):
            difference = np.abs(np.asarray(actual) - np.asarray(expected))
            print(f"絶対誤差: {difference.tolist()}")
            print(f"最大絶対誤差: {float(np.max(difference)):.17g}、許容誤差: 0.0001")
            np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-4)
        elif isinstance(expected, float):
            np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-4)
        else:
            assert actual == expected

    def runTestCase(category, target, name, overview, inputs, code, expected, execute):
        # 実関数を実行し、期待値と実際の値を同じ形式で比較する。不合格時は停止する。
        counts[category] += 1
        print(f"\n[{category} {counts[category]}] {name}")
        print(f"対象関数 : {target}")
        print(f"概要     : {overview}")
        print(f"入力     : {pformat(inputs, sort_dicts=False)}")
        print(f"実行コード: {code}")
        print(f"期待条件 : 構造・型は一致、浮動小数点はrtol=0.0、atol=1e-4: {pformat(expected, sort_dicts=False)}")
        print(f"期待出力 : {pformat(expected, sort_dicts=False)}")
        try:
            actual = execute()
            print(f"実際の出力: {pformat(actual, sort_dicts=False)}")
            assertExpected(actual, expected)
        except Exception as error:
            print(f"例外     : {type(error).__name__}: {error}")
            print("結果     : 不合格")
            raise
        print("出力比較 : 一致")
        print("結果     : 合格")

    images = np.array([
        [[[0.0, 10.0, 20.0], [30.0, 40.0, 255.0]],
         [[5.0, 15.0, 25.0], [35.0, 45.0, 55.0]]],
        [[[100.0, 110.0, 120.0], [130.0, 140.0, 150.0]],
         [[105.0, 115.0, 125.0], [135.0, 145.0, 155.0]]],
    ])
    stack = makeStack(images)

    # 個別テスト1: calcDataCost()の段階的実装の型・shape・既知出力を確認する。
    runTestCase(
        "個別テスト", "calcDataCost", "現段階のデータコストの出力",
        "実関数へ焦点スタックを入力し、Gaussian集約による(K,H,W)の既知コスト配列と比較します。",
        describe(stack), "calcDataCost(stack)",
        {"型": "ndarray", "shape": (2, 2, 3), "要素の型": "float64",
         "値": [[[0.0020413787743422166,0.0020447762018451204,0.0020361529269931826],[0.002042929655685213,0.0020463378528307002,0.0020377161746306916]],[[0.0003271219620900221,0.0003279951212481102,0.0003269374348227151],[0.0003273091238438401,0.00032818282604201967,0.0003271245760523234]]]},
        lambda: describe(calcDataCost(stack)),
    )

    # 個別テスト2: determineLabelsByAlphaExpansion()の仮置きの型・shapeを確認する。
    dataCost = np.zeros((2, 2, 3), dtype=float)
    runTestCase(
        "個別テスト", "determineLabelsByAlphaExpansion", "仮置きラベルの出力",
        "実際の仮置き関数へコストと重み0.04を渡し、整数ラベル0の配列と比較します。",
        {"dataCost": describe(dataCost), "smoothnessWeight": SMOOTHNESS_WEIGHT},
        "determineLabelsByAlphaExpansion(dataCost, SMOOTHNESS_WEIGHT)",
        {"型": "ndarray", "shape": (2, 3), "要素の型": str(np.dtype(int)),
         "値": [[0, 0, 0], [0, 0, 0]]},
        lambda: describe(determineLabelsByAlphaExpansion(dataCost, SMOOTHNESS_WEIGHT)),
    )

    # 個別テスト3: initAIFImage()へ1枚の既知画像を直接渡し、全画素を比較する。
    singleStack = makeStack(np.array([[[[1.0, 2.0], [3.0, 4.0]]]]))
    runTestCase(
        "個別テスト", "initAIFImage", "1枚の画像の画素取得",
        "1枚の画像から全画素が同じ座標へ格納されることを確認します。",
        describe(singleStack), "initAIFImage(singleStack)",
        {"型": "ndarray", "shape": (1, 2, 2), "要素の型": "float64",
         "値": [[[1.0, 2.0], [3.0, 4.0]]]},
        lambda: describe(initAIFImage(singleStack)),
    )

    # 統合テスト1: initAIFImage()と実際のコスト関数と仮置きラベル関数を通して既知画像を生成する。
    def testIntegratedFlow():
        # 出力は直接比較し、入力画像が変更されないことと値域も検証する。
        original = stack.img.copy()
        output = initAIFImage(stack)
        np.testing.assert_array_equal(stack.img, original)
        assert np.all((output >= 0.0) & (output <= 255.0))
        return {"画像": describe(output), "入力変更なし": True}

    runTestCase(
        "統合テスト", "initAIFImage", "全チャネル・長方形画像の画素選択",
        "仮置きラベル0に対応する先頭画像を、全チャネル・同一座標から取得します。",
        describe(stack), "initAIFImage(stack)",
        {"画像": {"型": "ndarray", "shape": (2, 2, 3), "要素の型": "float64",
                  "値": [[[0.0, 10.0, 20.0], [30.0, 40.0, 255.0]],
                         [[5.0, 15.0, 25.0], [35.0, 45.0, 55.0]]]},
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
        # FocalStack自身の入力チェックで止めず、initAIFImage()の検証へ直接入力する。
        if invalidImages is not None:
            value = makeStack(images.copy())
            value.img = invalidImages

        def testInvalidInput(argument=value):
            try:
                initAIFImage(argument)
            except (TypeError, ValueError) as error:
                return f"{type(error).__name__}: {error}"
            raise AssertionError("期待した例外が発生しませんでした")

        runTestCase(
            "異常系テスト", "initAIFImage", name,
            "実関数へ不正な入力を渡し、例外の型と日本語メッセージを比較します。",
            describe(value), "initAIFImage(value)", expected, testInvalidInput,
        )

    print("\ninitAIFImage 集計")
    for category, count in counts.items():
        print(f"{category}: {count}/{count}件合格")
    total = sum(counts.values())
    print(f"全テスト合格: {total}/{total}")
