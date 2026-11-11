import sys
from pathlib import Path
from pprint import pformat

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.modules.depthFromDefocus import (
    FocalStack, alternatingMinimization, calcMSE, depthFromDefocus,
    makeGaussianFullKernel, optimizeAIFImage, optimizeDepthMap,
)


if __name__ == "__main__":
    counts = {"個別テスト": 0, "統合テスト": 0, "異常系テスト": 0}

    def makeStack(images=None):
        # 全て実際のクラスを使用し、正常な画像・光学パラメータを直接渡す。
        if images is None:
            images = np.array([[[[1., 2.]], [[3., 4.]]], [[[5., 6.]], [[7., 8.]]]])
        return FocalStack(images, 0.05, np.arange(1, images.shape[0] + 1, dtype=float),
                          0.01, 1.0)

    def describe(value):
        # 表示用に型・shape・値を記録するだけで、実際の入出力は加工しない。
        if isinstance(value, FocalStack):
            return {key: describe(item) for key, item in vars(value).items()}
        if isinstance(value, np.ndarray):
            return {"型": "ndarray", "shape": value.shape,
                    "要素型": str(value.dtype), "値": value.tolist()}
        if isinstance(value, tuple):
            return tuple(describe(item) for item in value)
        return value

    def inputContract(value):
        # optimizeAIFImageは入力内容の変更を許すため、型・shapeだけを確認する。
        if isinstance(value, FocalStack):
            return (type(value), {key: inputContract(item) for key, item in vars(value).items()})
        if isinstance(value, np.ndarray):
            return (type(value), value.shape, np.issubdtype(value.dtype, np.floating))
        return type(value)

    def checkImage(actual, expected):
        # 画像の型・shapeは厳密に、浮動小数点の既知値は共通の許容誤差で比較する。
        assert actual["型"] == expected["型"] and actual["shape"] == expected["shape"]
        assert np.issubdtype(np.dtype(actual["要素型"]), np.floating)
        values = np.asarray(actual["値"])
        assert np.all(np.isfinite(values)) and np.all((0. <= values) & (values <= 255.))
        np.testing.assert_allclose(values, expected["値"], rtol=0.0, atol=1e-4)

    def run(category, name, function, inputs, expected, intermediateExpected=None):
        counts[category] += 1
        print(f"\n[{category} {counts[category]}] {name}")
        print(f"対象関数: {function.__name__}")
        print(f"概要: {name}の実出力を既知値または深度の不変条件と比較する（実際の勾配・近接演算を使用）")
        print(f"入力: {pformat({key: describe(value) for key, value in inputs.items()}, sort_dicts=False)}")
        print(f"実行コード: {function.__name__}(**inputs)")
        print("期待条件: 型・shape・値・日本語例外が一致。optimizeAIFImageの入力は型・shapeのみ保持、他は入力内容も保持")
        print(f"期待出力: {pformat(expected, sort_dicts=False)}")
        if intermediateExpected is not None:
            print(f"中間値の期待出力: {pformat(intermediateExpected, sort_dicts=False)}")
        original = {key: describe(value) for key, value in inputs.items()}
        originalContract = {key: inputContract(value) for key, value in inputs.items()}
        try:
            if isinstance(expected, str):
                try:
                    actual = function(**inputs)
                except (TypeError, ValueError) as error:
                    actual = f"{type(error).__name__}: {error}"
            else:
                observed = []
                observedMSE = []
                kernelBefore = []
                imageBefore = []
                receivedIterations = []
                returnedIterations = []

                def observe(frame, event, argument):
                    # 読み取り専用の観測。モック置換、ローカル変数への代入、戻り値の変更はしない。
                    if frame.f_back is None or frame.f_back.f_code is not alternatingMinimization.__code__:
                        return None
                    if frame.f_code is makeGaussianFullKernel.__code__ and event == "return":
                        kernelBefore.append(argument.copy())
                    if frame.f_code is optimizeAIFImage.__code__ and event == "call":
                        receivedIterations.append(frame.f_locals["iterationTimes"])
                        assert frame.f_locals["gaussianFullKernel"] is frame.f_back.f_locals["gaussianFullKernel"]
                        np.testing.assert_array_equal(frame.f_locals["gaussianFullKernel"], kernelBefore[-1])
                    if frame.f_code is optimizeAIFImage.__code__ and event == "return":
                        assert type(argument) is tuple and len(argument) == 2 and type(argument[1]) is int
                        imageBefore.append(argument[0].copy())
                        returnedIterations.append(argument[1])
                    if frame.f_code is calcMSE.__code__ and event == "call":
                        values = frame.f_back.f_locals
                        assert values["iterationTimes"] == returnedIterations[-1]
                        # 完成したblurStackがMSEへ渡る時点で、配列をコピーして記録する。
                        record = {key: values[key].copy() for key in ("I", "A", "blurStack", "J", "AIFImage")}
                        record["Iのチャネルshape"] = [row.shape for row in values["I"]]
                        record["blurStackのチャネルshape"] = [row.shape for row in values["blurStack"]]
                        assert frame.f_locals["blurStack"] is values["blurStack"]
                        assert frame.f_locals["allImg"] is values["J"]
                        np.testing.assert_array_equal(values["A"], kernelBefore[-1])
                        assert values["A"] is values["gaussianFullKernel"]
                        np.testing.assert_array_equal(values["AIFImage"], imageBefore[-1])
                        observed.append(record)
                    if frame.f_code is calcMSE.__code__ and event == "return":
                        observedMSE.append(argument)
                    return observe

                previousTrace = sys.gettrace()
                try:
                    if intermediateExpected is not None:
                        sys.settrace(observe)
                    actual = function(**inputs)
                finally:
                    if intermediateExpected is not None:
                        sys.settrace(previousTrace)
                if intermediateExpected is not None:
                    expectedMSE = intermediateExpected["MSE"]
                    expectedCount = intermediateExpected["反復回数"]
                    print(f"反復回数の期待出力: {expectedCount}、実際の出力: {len(observed)}")
                    print(f"各反復のMSEの期待出力: {[expectedMSE] * expectedCount}")
                    print(f"各反復のMSEの実際の出力: {observedMSE}")
                    assert len(observed) == expectedCount
                    np.testing.assert_allclose(observedMSE, [expectedMSE] * expectedCount, rtol=0.0, atol=1e-4)
                    # 前の返却回数を次の入力へ引き継ぎ、倍率を重複して適用しないことを確認する。
                    expectedIterations = [200]
                    for _ in range(expectedCount):
                        expectedIterations.append(int(np.floor(expectedIterations[-1] * 1.05)))
                    print(f"今回回数の期待値: {expectedIterations[:-1]}、実際: {receivedIterations}")
                    print(f"次回用回数の期待値: {expectedIterations[1:]}、実際: {returnedIterations}")
                    assert receivedIterations == expectedIterations[:-1]
                    assert returnedIterations == expectedIterations[1:]
                    # 全反復の内部行列を比較する。観測のみで入出力には介入しない。
                    for record in observed:
                        for key, value in record.items():
                            if isinstance(value, np.ndarray):
                                np.testing.assert_allclose(value, observed[0][key], rtol=0.0, atol=1e-4)
                            else:
                                np.testing.assert_equal(value, observed[0][key])
                    middle = observed[0]
                    for key in ("I", "A", "blurStack", "J"):
                        assert isinstance(middle[key], np.ndarray)
                        assert np.issubdtype(middle[key].dtype, np.floating)
                    shown = {key: describe(value) for key, value in middle.items()}
                    print(f"中間値の実際の出力: {pformat(shown, sort_dicts=False)}")
                    for key, value in middle.items():
                        if isinstance(value, np.ndarray):
                            expectedValue = intermediateExpected[key]
                            assert shown[key]["型"] == expectedValue["型"]
                            assert value.shape == expectedValue["shape"]
                            assert str(value.dtype) == expectedValue["要素型"]
                            difference = np.abs(value - np.asarray(expectedValue["値"]))
                            print(f"中間値{key}の絶対誤差: {difference.tolist()}、許容誤差: 0.0001")
                            np.testing.assert_allclose(value, expectedValue["値"], rtol=0.0, atol=1e-4)
                        else:
                            np.testing.assert_equal(shown[key], intermediateExpected[key])
                # MSEは実計算のスカラー型、他は画像・深度の公開契約も確認する。
                if function is calcMSE:
                    assert type(actual) is float
                actual = describe(actual)
            print(f"実際の出力: {pformat(actual, sort_dicts=False)}")
            if function in (optimizeDepthMap, alternatingMinimization, depthFromDefocus) and not isinstance(actual, str):
                # 深度の真値は未検証。全値は表示した上で、型・shape・範囲を直接検証する。
                depthShown = actual[0] if isinstance(actual, tuple) else actual
                goal = expected[0] if isinstance(expected, tuple) else expected
                values = np.asarray(depthShown["値"])
                assert depthShown["型"] == "ndarray" and depthShown["shape"] == goal["shape"]
                assert np.issubdtype(np.dtype(depthShown["要素型"]), np.floating)
                assert np.all(np.isfinite(values)) and np.all((0.1 <= values) & (values <= 10.0))
                if isinstance(actual, tuple):
                    checkImage(actual[1], expected[1])
            elif function is optimizeAIFImage and not isinstance(actual, str):
                assert type(actual) is tuple and len(actual) == 2
                assert type(actual[1]) is int and actual[1] == expected[1]
                checkImage(actual[0], expected[0])
            else:
                assert actual == expected
            if function is optimizeAIFImage:
                assert {key: inputContract(value) for key, value in inputs.items()} == originalContract
            else:
                np.testing.assert_equal({key: describe(value) for key, value in inputs.items()}, original)
        except Exception:
            print("出力比較: 不一致\n結果: 不合格")
            raise
        print("出力比較: 一致\n結果: 合格")

    def depthExpected(shape):
        return {"型": "ndarray", "shape": shape,
                "条件": "np.isfinite(depth).all() and np.all((0.1 <= depth) & (depth <= 10.0))、浮動小数点要素"}

    stack = makeStack()
    initial = np.array([[[9., 10.]], [[11., 12.]]])
    depth = np.ones((1, 2), dtype=float)
    meanImage = np.array([[[3., 4.]], [[5., 6.]]])

    # 個別テスト1: 深度更新の実関数へ入力し、型・shape・探索範囲を確認する。
    run("個別テスト", "深度更新の接続と不変条件", optimizeDepthMap,
        {"AIFImage": initial, "focalStack": stack}, depthExpected((1, 2)))

    # 個別テスト2: ボケ半径が閾値未満の撮影条件で、2画像分の単位行列を確認する。
    run("個別テスト", "NumPyカーネル生成の実計算", makeGaussianFullKernel,
        {"depthMap": depth, "focalStack": stack},
        {"型": "ndarray", "shape": (4, 2), "要素型": "float64",
         "値": [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]})

    # 個別テスト3: 1〜8の二乗和204を全8要素で割り、MSE=25.5を確認する。
    run("個別テスト", "実MSEの既知計算", calcMSE,
        {"blurStack": np.zeros((2, 4)), "allImg": stack.allImg}, 25.5)

    # 個別テスト4: 反復本体へ初期画像を直接渡し、深度とAIFの既知出力を比較する。
    run("個別テスト", "反復本体の接続と戻り値", alternatingMinimization,
        {"initialAIFImage": initial, "focalStack": stack}, (depthExpected((1, 2)), describe(meanImage)))

    # 個別テスト5: 値域の境界0と255を含む1画像・1チャネルで形状と値を確認する。
    border = np.array([[[0., 255.]]])
    borderStack = makeStack(border[np.newaxis])
    run("個別テスト", "画像値の両端と単一チャネル", alternatingMinimization,
        {"initialAIFImage": border, "focalStack": borderStack}, (depthExpected((1, 2)), describe(border)))

    # 個別テスト6: dtype=floatのAIF画像を本体へ入力し、保持される値と型を確認する。
    single = np.array(initial, dtype=float)
    run("個別テスト", "floatのAIF入力", alternatingMinimization,
        {"initialAIFImage": single, "focalStack": stack}, (depthExpected((1, 2)), describe(meanImage)))

    # 個別テスト7: 実関数へ入力し、2チャネルと非正方カーネルの内部shape・全値を観測する。
    # Iは各行を同じチャネルの画素として保持し、Aは転置せず(4,2)の向きで使用する。
    middleExpected = {
        "MSE": 4.0,
        "反復回数": 40,
        "I": describe(np.array([[3., 4.], [5., 6.]])),
        "A": describe(np.array([[1., 0.], [0., 1.], [1., 0.], [0., 1.]])),
        "blurStack": describe(np.array([[3., 4., 3., 4.], [5., 6., 5., 6.]])),
        "J": describe(np.array([[1., 2., 5., 6.], [3., 4., 7., 8.]])),
        "AIFImage": describe(meanImage),
        "Iのチャネルshape": [(2,), (2,)],
        "blurStackのチャネルshape": [(4,), (4,)],
    }
    run("個別テスト", "チャネル別ボケ生成の内部shape・値・MSEへの接続", alternatingMinimization,
        {"initialAIFImage": initial, "focalStack": stack},
        (depthExpected((1, 2)), describe(meanImage)), middleExpected)

    # 個別テスト8: 1画像・単位カーネルの既知解で、非ゼロ画素の並びと初回終了を確認する。
    squareInitial = np.array([[[9., 10.], [11., 12.]], [[13., 14.], [15., 16.]]])
    squareStack = makeStack(np.array([[[[1., 2.], [3., 4.]], [[5., 6.], [7., 8.]]]]))
    squareExpected = {
        "MSE": 0.0,
        "反復回数": 1,
        "I": describe(np.array([[1., 2., 3., 4.], [5., 6., 7., 8.]])),
        "A": describe(np.eye(4, dtype=float)),
        "blurStack": describe(np.array([[1., 2., 3., 4.], [5., 6., 7., 8.]])),
        "J": describe(np.array([[1., 2., 3., 4.], [5., 6., 7., 8.]])),
        "AIFImage": describe(squareStack.img[0]),
        "Iのチャネルshape": [(4,), (4,)],
        "blurStackのチャネルshape": [(4,), (4,)],
    }
    run("個別テスト", "2×2画像の非ゼロ画素順序と初回終了", alternatingMinimization,
        {"initialAIFImage": squareInitial, "focalStack": squareStack},
        (depthExpected((2, 2)), describe(squareStack.img[0])), squareExpected)

    # 個別テスト9: 正規方程式の既知解[82/35,154/35]・[152/35,224/35]と比較する。
    run("個別テスト", "AIF更新画像と次回用回数の契約", optimizeAIFImage,
        {"gaussianFullKernel": np.array([[1., 0.], [0., 1.], [0.5, 0.5], [0.25, 0.75]]),
         "focalStack": stack, "AIFImage": initial, "iterationTimes": 200},
        (describe(np.array([[[82. / 35, 154. / 35]], [[152. / 35, 224. / 35]]])), 210))

    # 個別テスト10: 実MSE=0なら最初の反復で終了することを読み取り専用で観測する。
    zero = np.zeros((1, 1, 1), dtype=float)
    zeroExpected = {"MSE": 0.0, "反復回数": 1,
                    "I": describe(np.zeros((1, 1))), "A": describe(np.ones((1, 1))),
                    "blurStack": describe(np.zeros((1, 1))), "J": describe(np.zeros((1, 1))),
                    "AIFImage": describe(zero), "Iのチャネルshape": [(1,)],
                    "blurStackのチャネルshape": [(1,)]}
    run("個別テスト", "実MSEが閾値以下なら初回で終了", alternatingMinimization,
        {"initialAIFImage": zero, "focalStack": makeStack(zero[np.newaxis])},
        (depthExpected((1, 1)), describe(zero)), zeroExpected)

    # 統合テスト1: ラベル決定・交互反復の実関数を通し、2枚目の画像を選ぶ既知結果を確認する。
    images = np.array([[[[0., 0.]]], [[[255., 255.]]]])
    run("統合テスト", "Depth from Defocusからの接続", depthFromDefocus,
        {"focalStack": makeStack(images)},
        (depthExpected((1, 2)), describe(np.full((1, 1, 2), 127.5))))

    # 異常系テスト1〜4: 各引数のNoneと代表的な不適切型1種を直接入力する。
    invalid = [
        ("初期AIFがNone", "initialAIFImage", None, "TypeError: initialAIFImageにNoneは指定できません"),
        ("初期AIFがstr", "initialAIFImage", "image", "TypeError: initialAIFImageはnp.ndarray型である必要があります"),
        ("焦点スタックがNone", "focalStack", None, "TypeError: focalStackにNoneは指定できません"),
        ("焦点スタックがstr", "focalStack", "stack", "TypeError: focalStackはFocalStack型である必要があります"),
    ]
    # 異常系テスト5〜17: 初期画像の要素型・次元・各空軸・値域・shapeの不一致を確認する。
    invalid.extend([
        ("初期AIFの整数要素", "initialAIFImage", np.ones((2, 1, 2), dtype=int),
         "TypeError: initialAIFImageの要素は浮動小数点型である必要があります"),
        ("初期AIFの不正次元", "initialAIFImage", np.ones((2, 2)),
         "ValueError: initialAIFImageは(C, H, W)の形状である必要があります"),
    ])
    for axis, shape in [("C", (0, 1, 2)), ("H", (2, 0, 2)), ("W", (2, 1, 0))]:
        invalid.append(("初期AIFの" + axis + "が0", "initialAIFImage", np.empty(shape),
                        "ValueError: initialAIFImageの各軸は1以上である必要があります"))
    for name, value in [("NaN", np.nan), ("正の無限大", np.inf), ("負の無限大", -np.inf),
                        ("負値", -0.1), ("255超過", 255.1)]:
        values = initial.copy()
        values[0, 0, 0] = value
        message = ("initialAIFImageの要素は有限値である必要があります" if not np.isfinite(value)
                   else "initialAIFImageの値は0以上255以下である必要があります")
        invalid.append(("初期AIFの" + name, "initialAIFImage", values, "ValueError: " + message))
    for axis, shape in [("C", (1, 1, 2)), ("H", (2, 2, 2)), ("W", (2, 1, 1))]:
        invalid.append(("初期AIFの" + axis + "不一致", "initialAIFImage", np.ones(shape),
                        "ValueError: initialAIFImageのshapeはfocalStack.imgの(C, H, W)と一致する必要があります"))

    # 異常系テスト18〜39: 内部画像・連結行列の属性1箇所だけを不正にして実関数へ渡す。
    attributeCases = [
        ("img", "内部画像のstr", "image", "TypeError: focalStack.imgはnp.ndarray型である必要があります"),
        ("img", "内部画像の整数要素", np.ones((2, 2, 1, 2), dtype=int),
         "TypeError: focalStack.imgの要素は浮動小数点型である必要があります"),
        ("img", "内部画像の不正次元", np.ones((2, 1, 2)),
         "ValueError: focalStack.imgは(K, C, H, W)の形状である必要があります"),
        ("allImg", "連結行列のstr", "matrix", "TypeError: focalStack.allImgはnp.ndarray型である必要があります"),
        ("allImg", "連結行列の整数要素", np.ones((2, 4), dtype=int),
         "TypeError: focalStack.allImgの要素は浮動小数点型である必要があります"),
        ("allImg", "連結行列の不正次元", np.ones((2, 1, 4)),
         "ValueError: focalStack.allImgは(C, KHW)の形状である必要があります"),
        ("allImg", "連結行列の行数不一致", np.ones((1, 4)),
         "ValueError: focalStack.allImgは(C, KHW)の形状である必要があります"),
        ("allImg", "連結行列の列数不一致", np.ones((2, 3)),
         "ValueError: focalStack.allImgは(C, KHW)の形状である必要があります"),
    ]
    for axis, shape in [("K", (0, 2, 1, 2)), ("C", (2, 0, 1, 2)),
                        ("H", (2, 2, 0, 2)), ("W", (2, 2, 1, 0))]:
        attributeCases.append(("img", "内部画像の" + axis + "が0", np.empty(shape),
                               "ValueError: focalStack.imgの各軸は1以上である必要があります"))
    for attribute in ("img", "allImg"):
        for name, value in [("NaN", np.nan), ("正の無限大", np.inf), ("負の無限大", -np.inf),
                            ("負値", -0.1), ("255超過", 255.1)]:
            values = getattr(stack, attribute).copy()
            values.flat[0] = value
            message = (f"focalStack.{attribute}の要素は有限値である必要があります" if not np.isfinite(value)
                       else f"focalStack.{attribute}の値は0以上255以下である必要があります")
            attributeCases.append((attribute, attribute + "の" + name, values, "ValueError: " + message))
    for attribute, name, value, expected in attributeCases:
        invalidStack = makeStack()
        setattr(invalidStack, attribute, value)
        invalid.append((name, "focalStack", invalidStack, expected))

    for name, argument, value, expected in invalid:
        # 各ケースの他方の引数には、常に正常値を使用する。
        inputs = {"initialAIFImage": initial, "focalStack": stack}
        inputs[argument] = value
        run("異常系テスト", name, alternatingMinimization, inputs, expected)

    print("\n集計")
    for category, count in counts.items():
        print(f"{category}: {count}/{count}件合格")
    total = sum(counts.values())
    print(f"全テスト合格: {total}/{total}")
