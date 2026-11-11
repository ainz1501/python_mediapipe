import sys
from pathlib import Path
from pprint import pformat

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.modules.depthFromDefocus import FISTA, FocalStack, calcLipschitz, makeGaussianFullKernel, optimizeAIFImage


def makeInputs(shape=(2, 2, 1, 2)):
    # テスト用データの準備だけを行い、実際のクラス・関数を置き換えない。
    K, C, H, W = shape
    stack = FocalStack(np.arange(1, np.prod(shape) + 1, dtype=float).reshape(shape),
                       0.05, np.arange(1, K + 1, dtype=float), 0.01, 1.0)
    return {"gaussianFullKernel": np.tile(np.eye(H * W, dtype=float), (K, 1)),
            "focalStack": stack,
            "AIFImage": np.arange(9, 9 + C * H * W, dtype=float).reshape(C, H, W), "iterationTimes": 200}


def describe(value):
    # 全入力・全出力の表示専用。実際に関数へ渡す値は変更しない。
    if isinstance(value, FocalStack):
        return {key: describe(item) for key, item in vars(value).items()}
    if isinstance(value, np.ndarray):
        return {"型": "ndarray", "shape": value.shape, "要素型": str(value.dtype), "値": value.tolist()}
    if isinstance(value, tuple):
        return tuple(describe(item) for item in value)
    return value


def contract(value):
    # 本仕様は入力内容の変更を許可するため、型・shapeだけを保持条件として記録する。
    if isinstance(value, FocalStack):
        return (type(value), {key: contract(item) for key, item in vars(value).items()})
    if isinstance(value, np.ndarray):
        return (type(value), value.shape, np.issubdtype(value.dtype, np.floating))
    return type(value)


if __name__ == "__main__":
    counts = {"個別テスト": 0, "統合テスト": 0, "異常系テスト": 0}

    def run(category, name, function, inputs, expected, observe=False):
        counts[category] += 1
        print(f"\n[{category} {counts[category]}] {name}")
        print(f"対象関数: {function.__name__}\n概要: {name}")
        print(f"入力: {pformat({key: describe(value) for key, value in inputs.items()})}")
        print(f"実行コード: {function.__name__}(**inputs)")
        print("期待条件: 型・shape・値または日本語例外が一致。数値はrtol=0.0、atol=1e-4。入力内容の保持は要求せず型・shapeを確認")
        print(f"期待出力: {describe(expected)}")
        before = {key: contract(value) for key, value in inputs.items()}
        observed = []

        def trace(frame, event, argument):
            # 補助関数へ渡る実引数を読み取り専用で観測する。関数・引数・戻り値は差し替えない。
            if event == "call" and frame.f_back is not None and frame.f_back.f_code is optimizeAIFImage.__code__:
                if frame.f_code in (calcLipschitz.__code__, FISTA.__code__):
                    observed.append((frame.f_code.co_name, dict(frame.f_locals)))
            return trace

        previous = sys.gettrace()
        try:
            try:
                if observe:
                    sys.settrace(trace)
                actual = function(**inputs)
            except (TypeError, ValueError) as error:
                actual = f"{type(error).__name__}: {error}"
            finally:
                if observe:
                    sys.settrace(previous)
            print(f"実際の出力: {describe(actual)}")
            if isinstance(expected, str):
                assert actual == expected
            elif isinstance(expected, (np.ndarray, tuple)):
                image, goal = actual, expected
                if isinstance(expected, tuple):
                    assert type(actual) is tuple and len(actual) == 2
                    assert type(actual[1]) is int and actual[1] == expected[1]
                    image, goal = actual[0], expected[0]
                assert isinstance(image, np.ndarray) and image.shape == goal.shape
                assert np.issubdtype(image.dtype, np.floating)
                assert np.all(np.isfinite(image)) and np.all((0.0 <= image) & (image <= 255.0))
                np.testing.assert_allclose(image, goal, rtol=0.0, atol=1e-4)
            else:
                assert type(actual) is float and np.isfinite(actual)
                np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-4)
            if observe:
                print("補助関数の期待入力: calcLipschitz(A,100)の後、各チャネルでFISTA(Jc,Ic,A,4.0,200,1.05)。Jc=(4,1)、Ic=(2,1)、A=(4,2)。倍率をチャネル数分累積しない")
                print(f"補助関数の実際の入力: {[(name, {key: describe(value) for key, value in values.items()}) for name, values in observed]}")
                assert [name for name, _ in observed] == ["calcLipschitz", "FISTA", "FISTA"]
                lipschitzArgs = observed[0][1]
                assert lipschitzArgs["gaussianFullKernel"] is inputs["gaussianFullKernel"]
                assert lipschitzArgs["powerIterationTimes"] == 100
                for c, (_, fistaArgs) in enumerate(observed[1:]):
                    assert fistaArgs["A"] is inputs["gaussianFullKernel"]
                    assert type(fistaArgs["L"]) is float
                    np.testing.assert_allclose(fistaArgs["L"], 4.0, rtol=0.0, atol=1e-4)
                    assert fistaArgs["iterationTimes"] == 200
                    assert fistaArgs["iterationMagnification"] == 1.05
                    expectedJ = np.array([[1., 2., 5., 6.], [3., 4., 7., 8.]])[c].reshape(4, 1)
                    expectedI = np.array([[9., 10.], [11., 12.]])[c].reshape(2, 1)
                    print(f"チャネル{c}の期待Jc: {expectedJ.tolist()}、期待Ic: {expectedI.tolist()}")
                    np.testing.assert_array_equal(fistaArgs["J"], expectedJ)
                    np.testing.assert_array_equal(fistaArgs["I"], expectedI)
                    assert fistaArgs["A"].shape == (4, 2)
            assert before == {key: contract(value) for key, value in inputs.items()}
        except Exception:
            print("出力比較: 不一致\n結果: 不合格")
            raise
        print("出力比較: 一致\n結果: 合格")

    base = makeInputs()
    # 個別テスト1: 仮置き更新のゼロ解を画像形式へ戻し、次回用210回も受け取る。
    run("個別テスト", "横長画像と次回用回数の返却", optimizeAIFImage, base, (np.zeros_like(base["AIFImage"]), 210))
    # 個別テスト2: 縦長画像でも高さ・幅を取り違えずに復元する。
    vertical = makeInputs((2, 2, 2, 1))
    run("個別テスト", "縦長画像の復元", optimizeAIFImage, vertical, (np.zeros_like(vertical["AIFImage"]), 210))
    # 個別テスト3: 2×2画像を行優先で平坦化し、2チャネルを保って復元する。
    square = makeInputs((1, 2, 2, 2))
    run("個別テスト", "2次元画像とチャネルの復元", optimizeAIFImage, square, (np.zeros_like(square["AIFImage"]), 210))
    # 個別テスト4: 画像0・255を正常な非ゼロカーネルとともに渡す。
    border = makeInputs()
    border["AIFImage"] = np.array([[[0., 255.]], [[255., 0.]]], dtype=float)
    border["focalStack"] = FocalStack(np.repeat(border["AIFImage"][np.newaxis], 2, axis=0),
                                      0.05, np.array([1., 2.], dtype=float), 0.01, 1.0)
    run("個別テスト", "画像値境界と非ゼロカーネル", optimizeAIFImage, border, (np.zeros_like(border["AIFImage"]), 210))
    # 個別テスト5: A.T @ A=2倍の単位行列なので、実計算でL=4になる。
    run("個別テスト", "calcLipschitzの実計算と既知L", calcLipschitz,
        {"gaussianFullKernel": base["gaussianFullKernel"], "powerIterationTimes": 100}, 4.0)
    # 個別テスト6: 実FISTAと仮置きcalcFISTAUpdateを接続し、ゼロ解と次回用回数を確認する。
    run("個別テスト", "FISTAの2戻り値接続", FISTA,
        {"J": base["focalStack"].allImg[0].reshape(4, 1), "I": base["AIFImage"][0].reshape(2, 1),
         "A": base["gaussianFullKernel"], "L": 1.0, "iterationTimes": 200, "iterationMagnification": 1.05},
        (np.zeros((2, 1), dtype=float), 210))

    # 個別テスト7: カーネルの条件は有限・非負であり、画像値255の上限を適用しない。
    run("個別テスト", "カーネルには画像値上限を適用しない", optimizeAIFImage,
        dict(base, gaussianFullKernel=np.full((4, 2), 256., dtype=float)), (np.zeros_like(base["AIFImage"]), 210))

    # 統合テスト1: 実補助関数へ渡る行列・定数と、主関数での画像復元を観測する。
    run("統合テスト", "内部行列・L・反復条件の実引数接続", optimizeAIFImage,
        base, (np.zeros_like(base["AIFImage"]), 210), observe=True)
    # 統合テスト2: 実生成した非ゼロカーネルを主関数へ直接渡す。
    generated = makeInputs()
    generated["gaussianFullKernel"] = makeGaussianFullKernel(np.ones((1, 2), dtype=float), generated["focalStack"])
    run("統合テスト", "実カーネル生成からAIF更新への接続", optimizeAIFImage, generated, (np.zeros_like(generated["AIFImage"]), 210))

    # 異常系テスト1〜6: 全引数へNoneと不適切な型1種類を独立に入力する。
    for key in base:
        for value in (None, "不正"):
            kind = "FocalStack" if key == "focalStack" else "int" if key == "iterationTimes" else "np.ndarray"
            message = f"{key}にNoneは指定できません" if value is None else f"{key}は{kind}型である必要があります"
            run("異常系テスト", key + "の" + repr(value), optimizeAIFImage,
                dict(base, **{key: value}), "TypeError: " + message)

    # 異常系テスト: ゼロ行列はcalcLipschitzのゼロノルムとして拒否され、親も例外を返す。
    run("異常系テスト", "ゼロカーネルの計算不能例外が伝播", optimizeAIFImage,
        dict(base, gaussianFullKernel=np.zeros((4, 2), dtype=float)),
        "ValueError: wNormは0より大きい必要があります")
    # 異常系テスト: 今回の反復回数は1以上で、FISTAの入力検証へそのまま渡る。
    for value in (0, -1):
        run("異常系テスト", "今回の反復回数の" + str(value), optimizeAIFImage,
            dict(base, iterationTimes=value), "ValueError: iterationTimesは1以上である必要があります")

    # 異常系テスト: 4種類の配列それぞれで要素型・次元・各空軸・有限性・値域を検証する。
    arrays = (("gaussianFullKernel", base["gaussianFullKernel"], "(KHW, HW)"),
              ("AIFImage", base["AIFImage"], "(C, H, W)"),
              ("focalStack.img", base["focalStack"].img, "(K, C, H, W)"),
              ("focalStack.allImg", base["focalStack"].allImg, "(C, KHW)"))
    for name, array, shapeText in arrays:
        cases = [("整数要素", array.astype(int), f"TypeError: {name}の要素は浮動小数点型である必要があります"),
                 ("次元", array[np.newaxis], f"ValueError: {name}は{shapeText}の形状である必要があります")]
        if name.startswith("focalStack."):
            cases += [("None", None, f"TypeError: {name}にNoneは指定できません"),
                      ("不適切な型", "不正", f"TypeError: {name}はnp.ndarray型である必要があります")]
        for axis in range(array.ndim):
            shape = list(array.shape)
            shape[axis] = 0
            cases.append((f"空軸{axis}", np.empty(shape, dtype=float), f"ValueError: {name}の各軸は1以上である必要があります"))
        for value in (np.nan, np.inf, -np.inf, -1.) + (() if name == "gaussianFullKernel" else (256.,)):
            bad = array.copy()
            bad.flat[0] = value
            condition = ("要素は有限値である必要があります" if not np.isfinite(value) else
                         "値は0以上である必要があります" if value < 0 else "値は255以下である必要があります")
            cases.append((repr(value), bad, f"ValueError: {name}の{condition}"))
        for detail, value, expected in cases:
            inputs = makeInputs()
            if name.startswith("focalStack."):
                setattr(inputs["focalStack"], name.split(".")[1], value)
            else:
                inputs[name] = value
            run("異常系テスト", name + "の" + detail, optimizeAIFImage, inputs, expected)

    # 異常系テスト: 配列の次元は正常に保ち、対応する各軸の長さだけを不一致にする。
    for shape in ((1, 1, 2), (2, 2, 2), (2, 1, 1)):
        run("異常系テスト", "AIFImageの軸不一致" + str(shape), optimizeAIFImage,
            dict(base, AIFImage=np.ones(shape, dtype=float)),
            "ValueError: AIFImageのshapeはfocalStack.imgの(C, H, W)と一致する必要があります")
    for shape in ((3, 2), (4, 1)):
        run("異常系テスト", "カーネルの軸不一致" + str(shape), optimizeAIFImage,
            dict(base, gaussianFullKernel=np.ones(shape, dtype=float)),
            "ValueError: gaussianFullKernelは画像サイズに対応する(KHW, HW)の形状である必要があります")
    for shape in ((1, 4), (2, 3)):
        inputs = makeInputs()
        inputs["focalStack"].allImg = np.ones(shape, dtype=float)
        run("異常系テスト", "allImgの軸不一致" + str(shape), optimizeAIFImage, inputs,
            "ValueError: focalStack.allImgは画像サイズに対応する(C, KHW)の形状である必要があります")

    # 異常系テスト: 使用クラスで定めた光学属性の宣言型・正値・要素数を検証する。
    for key in ("focalLength", "apertureDiameter", "pixelSize"):
        for value in (None, "不正", 0., -1.):
            inputs = makeInputs()
            setattr(inputs["focalStack"], key, value)
            expected = (f"TypeError: focalStack.{key}はfloat型である必要があります" if not isinstance(value, float)
                        else f"ValueError: focalStack.{key}は0より大きい必要があります")
            run("異常系テスト", key + "の" + repr(value), optimizeAIFImage, inputs, expected)
    focusCases = [(None, "TypeError: focalStack.focusDistanceはnp.ndarray型である必要があります"),
                  ("不正", "TypeError: focalStack.focusDistanceはnp.ndarray型である必要があります"),
                  (np.array([1, 2]), "TypeError: focalStack.focusDistanceの要素は浮動小数点型である必要があります")]
    for shape in ((1,), (0,), (2, 1)):
        focusCases.append((np.ones(shape, dtype=float), "ValueError: focalStack.focusDistanceは画像枚数Kに一致する(K,)の形状である必要があります"))
    for value in (0., -1.):
        focusCases.append((np.array([1., value], dtype=float), "ValueError: focalStack.focusDistanceの要素は0より大きい必要があります"))
    for index, (value, expected) in enumerate(focusCases, 1):
        inputs = makeInputs()
        inputs["focalStack"].focusDistance = value
        run("異常系テスト", "focusDistanceの条件違反" + str(index), optimizeAIFImage, inputs, expected)

    print("\n未検証: calcFISTAUpdateの実勾配・投影・精度。ゼロ解は仮置きの接続値であり、最適解ではない")
    for category, count in counts.items():
        print(f"{category}: {count}/{count}件合格")
    print(f"全体: {sum(counts.values())}/{sum(counts.values())}件合格")
