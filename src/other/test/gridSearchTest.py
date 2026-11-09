import sys
from pathlib import Path
from pprint import pformat

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.modules.depthFromDefocus import (
    FocalStack, calcBlurPixel, calcMSE, gridSearch, makeGaussianBlurKernel, optimizeDepthMap,
)


if __name__ == "__main__":
    counts = {"個別テスト": 0, "統合テスト": 0, "異常系テスト": 0}

    def makeStack(images=None):
        # 空でない画像と正常な光学値を、実際のクラスへ直接渡す。
        if images is None:
            images = np.array([[[[0., 255.]]], [[[255., 0.]]]])
        # この共通入力では全候補のボケ半径を閾値未満にし、同点時の先頭優先を検証する。
        return FocalStack(images, 0.05, np.arange(1, len(images) + 1, dtype=float), 0.01, 1.0)

    def describe(value):
        # 表示用の変換だけを行い、関数へ入力する配列は変更しない。
        if isinstance(value, np.ndarray):
            return {"型": "ndarray", "shape": value.shape,
                    "要素型": str(value.dtype), "値": value.tolist()}
        if isinstance(value, FocalStack):
            return {key: describe(item) for key, item in vars(value).items()}
        if isinstance(value, tuple):
            return tuple(describe(item) for item in value)
        return value

    def run(category, name, function, inputs, expected, observeInputs=False):
        counts[category] += 1
        print(f"\n[{category} {counts[category]}] {name}")
        print(f"対象関数: {function.__name__}")
        print(f"概要: {name}。実出力を既知の接続結果または例外と比較する")
        before = pformat({key: describe(value) for key, value in inputs.items()}, sort_dicts=False)
        print(f"入力: {before}")
        print(f"実行コード: {function.__name__}(**inputs)")
        print("期待条件: 型・値・日本語例外が一致し、入力を保持する。区間はnear以上far以下")
        print(f"期待出力: {pformat(expected, sort_dicts=False)}")
        middle = []

        def observe(frame, event, argument):
            # ローカル変数はコピーして読むだけ。関数・入力・戻り値は差し替えない。
            if frame.f_back is None or frame.f_back.f_code is not gridSearch.__code__:
                return None
            if frame.f_code is calcMSE.__code__ and event == "call":
                middle.append({key: value.copy() for key, value in frame.f_locals.items()})
            return observe

        previous = sys.gettrace()
        try:
            if observeInputs:
                print("中間値の期待出力: blurStackはfloatの[[2,2],[6,6]]、allImgは[[2,10],[6,14]]。候補数3回")
                sys.settrace(observe)
            try:
                result = function(**inputs)
            except (TypeError, ValueError) as error:
                if not isinstance(expected, str):
                    raise
                result = f"{type(error).__name__}: {error}"
            finally:
                if observeInputs:
                    sys.settrace(previous)
            actual = describe(result)
            print(f"実際の出力: {pformat(actual, sort_dicts=False)}")
            if function is gridSearch and not isinstance(result, str):
                assert isinstance(result, tuple) and len(result) == 3
                assert all(type(value) is float for value in result[:2])
                assert isinstance(result[2], np.ndarray)
                assert result[2].shape == (inputs.get("SamplingNum", 100),)
                assert np.issubdtype(result[2].dtype, np.floating)
                assert np.all(np.isfinite(result[2])) and np.all(result[2] >= 0.0)
                assert inputs.get("near", 0.1) <= result[0] < result[1] <= inputs.get("far", 10.0)
                np.testing.assert_allclose(result[:2], expected, rtol=0.0, atol=1e-4)
            elif isinstance(result, np.ndarray):
                assert actual["型"] == expected["型"] and actual["shape"] == expected["shape"]
                assert actual["要素型"] == expected["要素型"]
                np.testing.assert_allclose(result, expected["値"], rtol=0.0, atol=1e-4)
            else:
                assert actual == expected
            if observeInputs:
                assert len(middle) == 3
                for item in middle:
                    shown = {key: describe(value) for key, value in item.items()}
                    print(f"中間値の実際の出力: {pformat(shown, sort_dicts=False)}")
                    for value in item.values():
                        assert isinstance(value, np.ndarray) and value.shape == (2, 2)
                        assert value.dtype == inputs["AIFImage"].dtype
                    np.testing.assert_allclose(item["blurStack"], [[2., 2.], [6., 6.]], rtol=0.0, atol=1e-4)
                    np.testing.assert_allclose(item["allImg"], [[2., 10.], [6., 14.]], rtol=0.0, atol=1e-4)
            after = pformat({key: describe(value) for key, value in inputs.items()}, sort_dicts=False)
            assert before == after
        except Exception as error:
            print(f"確認エラー: {type(error).__name__}: {error}")
            print("出力比較: 不一致\n結果: 不合格")
            raise
        print("出力比較: 一致\n結果: 合格")

    image = np.array([[[0., 255.]]])
    stack = makeStack()
    base = {"AIFImage": image, "focalStack": stack, "y": 0, "x": 1,
            "maxKernelSize": 3, "near": 1.0, "far": 3.0, "SamplingNum": 3}

    # 個別テスト1: 全候補が同じ恒等カーネルとなり、実際のMSEが同点で先頭を選ぶ。
    run("個別テスト", "デフォルト条件の同点と先頭候補", gridSearch,
        {"AIFImage": image, "focalStack": stack, "y": 0, "x": 1}, (0.1, 0.2))
    # 個別テスト2: 既知候補[1,2,3]の区間[1,2]とPython float型を確認する。
    run("個別テスト", "指定した候補深度の区間", gridSearch, base, (1.0, 2.0))
    # 個別テスト3: 最小サンプル数2と最小カーネルサイズ1を確認する。
    run("個別テスト", "候補数とカーネルサイズの最小境界", gridSearch,
        dict(base, SamplingNum=2, maxKernelSize=1), (1.0, 3.0))
    # 個別テスト4: 2画像・2チャネルを用い、対象座標の値と転置を読み取り専用で観測する。
    images = np.arange(1, 17, dtype=float).reshape(2, 2, 2, 2)
    square = images[0].copy()
    # 画素サイズを1とし、全候補で半径が閾値未満となる実カーネルを使う。
    squareStack = FocalStack(images, 0.05, np.array([1., 2.]), 0.01, 1.0)
    run("個別テスト", "対象座標・チャネル順・MSEへの転置", gridSearch,
        dict(base, AIFImage=square, focalStack=squareStack), (1.0, 2.0), True)
    # 個別テスト5: 行と列を入れ替えた別の有効座標と1画像・複数チャネルを入力する。
    run("個別テスト", "画像内の別座標", gridSearch,
        dict(base, AIFImage=square, focalStack=makeStack(square[np.newaxis]), y=1, x=0), (1.0, 2.0))
    # 個別テスト6: 合焦時の実カーネル生成へ直接入力し、中心1・他0を確認する。
    run("個別テスト", "合焦時の局所カーネル", makeGaussianBlurKernel,
        {"depth": 1.0, "focalLength": 0.05, "focusDistance": 1.0,
         "apertureDiameter": 0.01, "pixelSize": 0.000005, "maxKernelSize": 3, "minBlurRadius": 2},
        describe(np.array([[0., 0., 0.], [0., 1., 0.], [0., 0., 0.]])))
    # 個別テスト7: 境界で画像内4画素の合計を9で割る。再正規化しない。
    run("個別テスト", "画素畳み込みの境界積和", calcBlurPixel,
        {"AIFImage": square, "blurKernel": np.ones((3, 3)) / 9.0, "x": 1, "y": 0},
        describe(np.array([10. / 9., 26. / 9.], dtype=float)))
    # 個別テスト8〜10: 合焦候補だけMSE=0、他候補は正となる1画素画像で各分岐を確認する。
    # 他候補はsigma>=2の3行3列カーネルとなり、画像外が0なので生成画素は9未満になる。
    for focus, focalLength, expected in ((1.0, 0.5, (1.0, 2.0)),
                                        (2.0, 1.0, (1.0, 3.0)),
                                        (3.0, 1.0, (2.0, 3.0))):
        focused = np.array([[[[9.]]]], dtype=float)
        focusedStack = FocalStack(focused, focalLength, np.array([focus], dtype=float), 8.0, 0.25)
        run("個別テスト", f"合焦候補{focus}が唯一の最小MSE", gridSearch,
            {"AIFImage": focused[0], "focalStack": focusedStack, "y": 0, "x": 0,
             "maxKernelSize": 3, "near": 1.0, "far": 3.0, "SamplingNum": 3}, expected)
    # 統合テスト1: 共通入力の同点区間[0.1,0.2]から、黄金分割の初回左点を各画素へ格納する。
    run("統合テスト", "深度更新からグリッドサーチへの接続", optimizeDepthMap,
        {"AIFImage": image, "focalStack": stack}, describe(np.full((1, 2), 0.13819660112501053, dtype=float)))

    # 異常系テスト: 座標と末尾の探索条件について、None・代表型・数値条件を独立に確認する。
    for key in ("y", "x", "maxKernelSize", "near", "far", "SamplingNum"):
        typeName = "float" if key in ("near", "far") else "int"
        for value in (None, "invalid"):
            run("異常系テスト", key + "の" + repr(value), gridSearch,
                dict(base, **{key: value}), f"TypeError: {key}は{typeName}型である必要があります")
    for key, value in [("y", -1), ("y", 1), ("x", -1), ("x", 2)]:
        message = ("yは0以上画像の高さH未満である必要があります" if key == "y"
                   else "xは0以上画像の幅W未満である必要があります")
        run("異常系テスト", key + "の範囲違反" + str(value), gridSearch,
            dict(base, **{key: value}), "ValueError: " + message)
    for key, values, message in [
        ("maxKernelSize", [0, -1, 2], "maxKernelSizeは1以上の奇数である必要があります"),
        ("SamplingNum", [1, 0, -1], "SamplingNumは2以上である必要があります"),
        ("near", [0.0, -1.0, 3.0, 4.0], "深度範囲は0 < near < farを満たす必要があります"),
    ]:
        for value in values:
            run("異常系テスト", key + "の数値違反" + str(value), gridSearch,
                dict(base, **{key: value}), "ValueError: " + message)
    for key in ("near", "far"):
        for value in (np.nan, np.inf, -np.inf):
            run("異常系テスト", key + "の非有限値" + str(value), gridSearch,
                dict(base, **{key: value}), f"ValueError: {key}は有限値である必要があります")

    # 異常系テスト: boolはPythonではintの派生型だが、座標や候補数としては拒否する。
    for key in ("y", "x", "maxKernelSize", "SamplingNum"):
        run("異常系テスト", key + "のbool入力", gridSearch,
            dict(base, **{key: True}), f"TypeError: {key}はint型である必要があります")

    # 異常系テスト（画像・光学値）: 公開2引数のNoneと代表的な不適切型1種類を確認する。
    invalid = [
        ("AIF画像がNone", "AIFImage", None, "TypeError: AIFImageにNoneは指定できません"),
        ("AIF画像がstr", "AIFImage", "image", "TypeError: AIFImageはnp.ndarray型である必要があります"),
        ("焦点スタックがNone", "focalStack", None, "TypeError: focalStackにNoneは指定できません"),
        ("焦点スタックがstr", "focalStack", "stack", "TypeError: focalStackはFocalStack型である必要があります"),
    ]
    for name, argument, value, expected in invalid:
        inputs = dict(base)
        inputs[argument] = value
        run("異常系テスト", name, gridSearch, inputs, expected)

    # 異常系テスト（画像の条件）: 画像の要素型・次元・各空軸・有限値・値域を1項目ずつ確認する。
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
            inputs = dict(base, focalStack=makeStack())
            if target == "AIFImage":
                inputs["AIFImage"] = value
            else:
                inputs["focalStack"].img = value
            run("異常系テスト", target + "の" + name, gridSearch, inputs, expected)

    # 異常系テスト: C・H・Wそれぞれの不一致を、他の軸を正常に保って確認する。
    for axis, shape in [("C", (2, 1, 2)), ("H", (1, 2, 2)), ("W", (1, 1, 1))]:
        run("異常系テスト", axis + "の不一致", gridSearch,
            dict(base, AIFImage=np.ones(shape)),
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
            run("異常系テスト", attribute + "の" + name, gridSearch,
                dict(base, focalStack=invalidStack), message)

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
        run("異常系テスト", "合焦距離の" + name, gridSearch,
            dict(base, focalStack=invalidStack), expected)

    print("\n集計")
    for category, count in counts.items():
        print(f"{category}: {count}/{count}件合格")
    total = sum(counts.values())
    print(f"全テスト合格: {total}/{total}")
