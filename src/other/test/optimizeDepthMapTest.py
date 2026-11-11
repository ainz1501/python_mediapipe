import sys
from pathlib import Path
from pprint import pformat

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.modules.depthFromDefocus import (
    FocalStack, alternatingMinimization, goldenSectionSearch, gridSearch, optimizeDepthMap,
)


if __name__ == "__main__":
    counts = {"個別テスト": 0, "統合テスト": 0, "異常系テスト": 0}

    def makeStack(images=None):
        # 実際のFocalStackへ、空でない正常な画像と光学パラメータを渡す。
        if images is None:
            images = np.array([[[[0., 255.]]], [[[255., 0.]]]])
        return FocalStack(images, 0.05, np.arange(1, len(images) + 1, dtype=float),
                          0.01, 0.000005)

    def describe(value):
        # 入出力は変更せず、型・shape・全要素を同じ形式で表示する。
        if isinstance(value, np.ndarray):
            return {"型": "ndarray", "shape": value.shape,
                    "要素型": str(value.dtype), "値": value.tolist()}
        if isinstance(value, FocalStack):
            return {key: describe(item) for key, item in vars(value).items()}
        if isinstance(value, tuple):
            return tuple(describe(item) for item in value)
        return value

    def depthExpected(shape):
        return {"型": "ndarray", "shape": shape,
                "条件": "np.isfinite(depth).all() and np.all((0.1 <= depth) & (depth <= 10.0))、浮動小数点要素"}

    def run(category, name, function, inputs, expected):
        counts[category] += 1
        print(f"\n[{category} {counts[category]}] {name}")
        print(f"対象関数: {function.__name__}")
        print(f"概要: {name}。実関数に入力し、固定期待値または日本語例外と比較する")
        before = pformat({key: describe(value) for key, value in inputs.items()}, sort_dicts=False)
        print(f"入力: {before}")
        print(f"実行コード: {function.__name__}(**inputs)")
        print("期待条件: 型・shape・全値または例外が一致する。入力を保持し、深度は全要素0以上")
        print(f"期待出力: {pformat(expected, sort_dicts=False)}")
        try:
            try:
                # 入力を直接渡す。子関数・戻り値・定数の差し替えは行わない。
                result = function(**inputs)
            except (TypeError, ValueError) as error:
                if not isinstance(expected, str):
                    raise
                result = f"{type(error).__name__}: {error}"
            actual = describe(result)
            print(f"実際の出力: {pformat(actual, sort_dicts=False)}")
            if function in (optimizeDepthMap, alternatingMinimization) and not isinstance(result, str):
                # 最適化の真値は未確定なので、公開深度の型・shape・有限性・探索範囲を比較する。
                depth = result[0] if isinstance(result, tuple) else result
                goal = expected[0] if isinstance(expected, tuple) else expected
                assert isinstance(depth, np.ndarray) and depth.shape == goal["shape"]
                assert np.issubdtype(depth.dtype, np.floating)
                assert np.all(np.isfinite(depth)) and np.all((0.1 <= depth) & (depth <= 10.0))
                if isinstance(result, tuple):
                    imageGoal = expected[1]
                    assert isinstance(result[1], np.ndarray) and result[1].shape == imageGoal["shape"]
                    assert np.issubdtype(result[1].dtype, np.floating)
                    assert np.all(np.isfinite(result[1])) and np.all((0. <= result[1]) & (result[1] <= 255.))
            elif function is goldenSectionSearch and not isinstance(result, str):
                np.testing.assert_allclose(result, expected, rtol=0.0, atol=1e-4)
            elif function is gridSearch and not isinstance(result, str):
                assert actual[:2] == expected
            else:
                assert actual == expected
            # 仮置きのfloat契約と、主関数の深度型・非負条件も確認する。
            if function is gridSearch:
                assert isinstance(result, tuple) and len(result) == 3
                assert all(type(value) is float for value in result[:2])
                assert isinstance(result[2], np.ndarray)
                assert result[2].shape == (inputs.get("SamplingNum", 100),)
                assert np.issubdtype(result[2].dtype, np.floating)
                assert np.all(np.isfinite(result[2])) and np.all(result[2] >= 0.0)
            elif function is goldenSectionSearch:
                assert type(result) is float
            elif not isinstance(result, str):
                depth = result[0] if isinstance(result, tuple) else result
                assert isinstance(depth, np.ndarray)
                assert np.issubdtype(depth.dtype, np.floating)
                assert np.all(depth >= 0.0)
            after = pformat({key: describe(value) for key, value in inputs.items()}, sort_dicts=False)
            assert before == after
        except Exception as error:
            print(f"確認エラー: {type(error).__name__}: {error}")
            print("出力比較: 不一致\n結果: 不合格")
            raise
        print("出力比較: 一致\n結果: 合格")

    stack = makeStack()
    image = np.array([[[0., 255.]]])

    # 個別テスト1: 仕様の正常画像を直接入力し、深度配列1つと入力保持を確認する。
    run("個別テスト", "境界画素値を含む主関数の接続", optimizeDepthMap,
        {"AIFImage": image, "focalStack": stack}, depthExpected((1, 2)))

    # 個別テスト2: 全座標を処理する2チャネル2×2画像をdtype=floatで渡す。
    square = np.array([[[1., 2.], [3., 4.]], [[5., 6.], [7., 8.]]], dtype=float)
    run("個別テスト", "複数チャネル・float・2次元深度", optimizeDepthMap,
        {"AIFImage": square, "focalStack": makeStack(square[np.newaxis])},
        depthExpected((2, 2)))

    # 個別テスト3: 高さと幅が異なる画像で、深度マップの軸順を確認する。
    rectangle = np.array([[[1., 2.], [3., 4.], [5., 6.]]])
    run("個別テスト", "非正方画像の高さと幅", optimizeDepthMap,
        {"AIFImage": rectangle, "focalStack": makeStack(rectangle[np.newaxis])},
        depthExpected((3, 2)))

    # 個別テスト4: 最小サイズの画像を直接入力する。
    single = np.array([[[20.]]])
    run("個別テスト", "単一画素の深度", optimizeDepthMap,
        {"AIFImage": single, "focalStack": makeStack(single[np.newaxis])},
        depthExpected((1, 1)))

    # 個別テスト5・6: グリッドサーチの省略引数と明示引数を確認する。
    # 全候補の半径が閾値未満となる正常な光学値にし、実MSEが同点となる入力を使う。
    tieStack = FocalStack(stack.img, 0.05, np.array([1., 2.], dtype=float), 0.01, 1.0)
    gridInputs = {"AIFImage": image, "focalStack": tieStack, "y": 0, "x": 1}
    run("個別テスト", "グリッドサーチのデフォルト条件", gridSearch, gridInputs, (0.1, 0.2))
    run("個別テスト", "グリッドサーチの末尾引数", gridSearch,
        dict(gridInputs, maxKernelSize=17, near=0.1, far=10.0, SamplingNum=100), (0.1, 0.2))

    # 個別テスト7・8: 正の実MSEが同点で、100反復後に区間下限0.1へ近づく。
    goldenInputs = dict(gridInputs, optNear=0.1, optFar=0.2)
    run("個別テスト", "黄金分割探索のデフォルト", goldenSectionSearch, goldenInputs, 0.1)
    run("個別テスト", "黄金分割探索の末尾引数", goldenSectionSearch,
        dict(goldenInputs, maxIteretionLim=100, comvergenceTolerance=0.01), 0.1)

    # 統合テスト1: 実際の親から呼び出し、深度がカーネル生成へ渡る接続を確認する。
    run("統合テスト", "交互最小化からの深度更新", alternatingMinimization,
        {"initialAIFImage": image, "focalStack": stack},
        (depthExpected((1, 2)), {"型": "ndarray", "shape": (1, 1, 2),
                               "条件": "np.isfinite(AIFImage).all() and np.all((0 <= AIFImage) & (AIFImage <= 255))、浮動小数点要素"}))

    # 異常系テスト1〜4: 公開2引数のNoneと代表的な不適切型1種類を確認する。
    invalid = [
        ("AIF画像がNone", "AIFImage", None, "TypeError: AIFImageにNoneは指定できません"),
        ("AIF画像がstr", "AIFImage", "image", "TypeError: AIFImageはnp.ndarray型である必要があります"),
        ("焦点スタックがNone", "focalStack", None, "TypeError: focalStackにNoneは指定できません"),
        ("焦点スタックがstr", "focalStack", "stack", "TypeError: focalStackはFocalStack型である必要があります"),
    ]
    for name, argument, value, expected in invalid:
        inputs = {"AIFImage": image, "focalStack": stack}
        inputs[argument] = value
        run("異常系テスト", name, optimizeDepthMap, inputs, expected)

    # 異常系テスト5以降: 画像の要素型・次元・各空軸・有限値・値域を1項目ずつ確認する。
    for target in ("AIFImage", "focalStack.img"):
        normal = image if target == "AIFImage" else stack.img
        shapeText = "(C, H, W)" if target == "AIFImage" else "(K, C, H, W)"
        cases = [("整数要素", normal.astype(int), f"TypeError: {target}の要素は浮動小数点型である必要があります"),
                 ("次元違い", np.ones(normal.shape[1:]), f"ValueError: {target}は{shapeText}の形状である必要があります")]
        if target == "focalStack.img":
            cases.append(("不適切な型", "image", f"TypeError: {target}はnp.ndarray型である必要があります"))
        for axis in range(normal.ndim):
            shape = list(normal.shape)
            shape[axis] = 0
            cases.append((f"空軸{axis}", np.empty(shape), f"ValueError: {target}の各軸は1以上である必要があります"))
        for name, value in [("NaN", np.nan), ("正の無限大", np.inf), ("負の無限大", -np.inf),
                            ("負値", -0.1), ("255超過", 255.1)]:
            values = normal.copy()
            values.flat[0] = value
            message = (f"{target}の要素は有限値である必要があります" if not np.isfinite(value)
                       else f"{target}の値は0以上255以下である必要があります")
            cases.append((name, values, "ValueError: " + message))
        for name, value, expected in cases:
            inputs = {"AIFImage": image, "focalStack": makeStack()}
            if target == "AIFImage":
                inputs["AIFImage"] = value
            else:
                inputs["focalStack"].img = value
            run("異常系テスト", target + "の" + name, optimizeDepthMap, inputs, expected)

    # 異常系テスト: C・H・Wそれぞれの不一致を、他の軸を正常に保って確認する。
    for axis, shape in [("C", (2, 1, 2)), ("H", (1, 2, 2)), ("W", (1, 1, 1))]:
        run("異常系テスト", axis + "の不一致", optimizeDepthMap,
            {"AIFImage": np.ones(shape), "focalStack": stack},
            "ValueError: AIFImageのshapeはfocalStack.imgの(C, H, W)と一致する必要があります")

    # 異常系テスト: 光学スカラーの型と0・負値・非有限値を独立に検証する。
    for attribute in ("focalLength", "apertureDiameter", "pixelSize"):
        for name, value in [("None", None), ("str", "invalid"), ("0", 0.0), ("負値", -0.1),
                            ("NaN", np.nan), ("正の無限大", np.inf), ("負の無限大", -np.inf)]:
            invalidStack = makeStack()
            setattr(invalidStack, attribute, value)
            if name in ("None", "str"):
                message = f"TypeError: focalStack.{attribute}はfloat型である必要があります"
            elif np.isfinite(value):
                message = f"ValueError: focalStack.{attribute}は0より大きい必要があります"
            else:
                message = f"ValueError: focalStack.{attribute}は有限値である必要があります"
            run("異常系テスト", attribute + "の" + name, optimizeDepthMap,
                {"AIFImage": image, "focalStack": invalidStack}, message)

    # 異常系テスト: 合焦距離の型・要素型・shape・個数・数値条件を確認する。
    focusCases = [
        ("None", None, "TypeError: focalStack.focusDistanceはnp.ndarray型である必要があります"),
        ("str", "invalid", "TypeError: focalStack.focusDistanceはnp.ndarray型である必要があります"),
        ("整数要素", np.array([1, 2]), "TypeError: focalStack.focusDistanceの要素は浮動小数点型である必要があります"),
    ]
    for name, value in [("次元違い", np.array([[1., 2.]])), ("個数違い", np.array([1.])),
                        ("空配列", np.array([]))]:
        focusCases.append((name, value, "ValueError: focalStack.focusDistanceは画像枚数Kに一致する(K,)の形状である必要があります"))
    for name, value in [("0", 0.0), ("負値", -0.1), ("NaN", np.nan),
                        ("正の無限大", np.inf), ("負の無限大", -np.inf)]:
        message = ("要素は0より大きい必要があります" if np.isfinite(value) else "要素は有限値である必要があります")
        focusCases.append((name, np.array([1., value]), "ValueError: focalStack.focusDistanceの" + message))
    for name, value, expected in focusCases:
        invalidStack = makeStack()
        invalidStack.focusDistance = value
        run("異常系テスト", "合焦距離の" + name, optimizeDepthMap,
            {"AIFImage": image, "focalStack": invalidStack}, expected)

    print("\n集計")
    for category, count in counts.items():
        print(f"{category}: {count}/{count}件合格")
    total = sum(counts.values())
    print(f"全テスト合格: {total}/{total}")
