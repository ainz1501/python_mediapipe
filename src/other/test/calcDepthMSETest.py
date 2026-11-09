import inspect
import sys
from pathlib import Path
from pprint import pformat

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.modules.depthFromDefocus import FocalStack, calcDepthMSE, calcMSE, goldenSectionSearch, makeGaussianBlurKernel


if __name__ == "__main__":
    counts = {"個別テスト": 0, "統合テスト": 0, "異常系テスト": 0}

    def makeStack():
        return FocalStack(np.arange(1, 17, dtype=float).reshape(2, 2, 2, 2),
                          0.05, np.array([1., 2.], dtype=float), 0.01, 1.0)

    def describe(value):
        # 表示のためだけに変換し、関数へ渡す実際の入出力は変更しない。
        if isinstance(value, np.ndarray):
            return {"shape": value.shape, "要素型": str(value.dtype), "値": value.tolist()}
        if isinstance(value, FocalStack):
            return {key: describe(item) for key, item in vars(value).items()}
        return value

    def run(category, name, function, inputs, expected, observe=False):
        counts[category] += 1
        print(f"\n[{category} {counts[category]}] {name}")
        print(f"対象関数: {function.__name__}\n概要: {name}")
        before = pformat({key: describe(value) for key, value in inputs.items()})
        print(f"入力: {before}\n実行コード: {function.__name__}(**inputs)")
        print("期待条件: type(出力) is float、有限かつ0以上。rtol=0.0、atol=1e-4。例外は型と日本語メッセージが一致。入力保持")
        print(f"期待出力: {expected!r}")
        observed = []

        def trace(frame, event, argument):
            # 実際のMSE入力を読み取り専用で観測する。関数・引数・戻り値は置換しない。
            if frame.f_code is calcMSE.__code__ and event == "call" and frame.f_back.f_code is calcDepthMSE.__code__:
                observed.append({key: value.copy() for key, value in frame.f_locals.items()})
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
            print(f"実際の出力: {actual!r}")
            if isinstance(expected, str):
                assert actual == expected
            else:
                assert type(actual) is float and np.isfinite(actual) and actual >= 0.0
                np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-4)
            if observe:
                print("中間値の期待出力: blurStack=[[2,2],[6,6]]、allImg=[[2,10],[6,14]]、ともにshape(2,2)、dtype=float")
                print(f"中間値の実際の出力: {[{key: describe(value) for key, value in item.items()} for item in observed]}")
                assert len(observed) == 1
                for key, expectedArray in (("blurStack", [[2., 2.], [6., 6.]]), ("allImg", [[2., 10.], [6., 14.]])):
                    array = observed[0][key]
                    assert array.shape == (2, 2) and array.dtype == np.dtype(float)
                    np.testing.assert_allclose(array, expectedArray, rtol=0.0, atol=1e-4)
            assert before == pformat({key: describe(value) for key, value in inputs.items()})
        except Exception:
            print("出力比較: 不一致\n結果: 不合格")
            raise
        print("出力比較: 一致\n結果: 合格")

    settings = inspect.signature(makeGaussianBlurKernel).parameters
    print("実行時カーネル設定:", {key: settings[key].default for key in ("maxKernelSize", "minBlurRadius")})
    stack = makeStack()
    base = {"depth": 1.5, "AIFImage": stack.img[0].copy(), "focalStack": stack, "y": 0, "x": 1}
    # 個別テスト1: 生成値[2,6]が2画像分並び、二乗差(0+0+64+64)/4=32になる。
    run("個別テスト", "画像順・チャネル順・転置・既知MSE", calcDepthMSE, base, 32.0, True)
    # 個別テスト2: AIFを1だけ増やすと、二乗差(1+1+49+49)/4=25になる。
    run("個別テスト", "生成画素が異なる既知MSE", calcDepthMSE, dict(base, AIFImage=base["AIFImage"] + 1.), 25.0)
    # 個別テスト3: 異なるy・xでも同じ画像順で取得し、MSE=32となる。
    run("個別テスト", "行列座標を入れ替えた別画素", calcDepthMSE, dict(base, y=1, x=0), 32.0)
    # 個別テスト4: ゼロ生成画像で、入力画素[2,6,10,14]の二乗平均は84になる。
    run("個別テスト", "ゼロ生成画像", calcDepthMSE, dict(base, AIFImage=np.zeros_like(base["AIFImage"])), 84.0)
    # 個別テスト5: 1画像・1チャネル・1画素が合焦し、MSE=0となる。
    focused = FocalStack(np.array([[[[9.]]]], dtype=float), 0.5, np.array([1.], dtype=float), 1.0, 1.0)
    run("個別テスト", "合焦時の1画素", calcDepthMSE,
        {"depth": 1.0, "AIFImage": focused.img[0], "focalStack": focused, "y": 0, "x": 0}, 0.0)
    # 個別テスト6: 最大の画素差255を二乗し、正規化せず65025を返す。
    maximum = FocalStack(np.full((1, 1, 1, 1), 255., dtype=float), 0.5, np.array([1.], dtype=float), 1.0, 1.0)
    run("個別テスト", "画像値の上下限", calcDepthMSE,
        {"depth": 1.0, "AIFImage": np.zeros((1, 1, 1), dtype=float), "focalStack": maximum, "y": 0, "x": 0}, 65025.0)
    # 統合テスト1: sigma=2・既定17の非自明なGaussianを実際に生成して画素計算する。
    # 固定期待値はDecimal精度60桁で独立計算。中心重み=1/(sum(exp(-i*i/8), i=-8..8))**2。
    blurred = FocalStack(np.zeros((1, 1, 1, 1), dtype=float), 1.0, np.array([2.], dtype=float), 2.0, 0.25)
    run("統合テスト", "既定Gaussian・画像外0・画素計算・MSE", calcDepthMSE,
        {"depth": 4.0, "AIFImage": np.array([[[9.]]], dtype=float), "focalStack": blurred, "y": 0, "x": 0}, 0.12824364321614135)
    # 統合テスト2: 同一の焦点スタック画像とAIFを渡すと実MSE=0で初回の左点を返す。
    same = FocalStack(np.repeat(stack.img[:1], 2, axis=0), 0.05, np.array([1., 2.], dtype=float), 0.01, 1.0)
    run("統合テスト", "黄金分割探索から実MSEを評価", goldenSectionSearch,
        {"optNear": 1.0, "optFar": 2.0, "AIFImage": same.img[0], "focalStack": same, "y": 0, "x": 1}, 1.381966011250105)

    # 異常系テスト1〜10: 全引数のNoneと不適切な型1種類を直接入力する。
    normal = dict(base)
    for key in normal:
        for value in (None, "不正"):
            if key == "depth":
                message = "depthにNoneは指定できません" if value is None else "depthは浮動小数点スカラーである必要があります"
            elif key in ("AIFImage", "focalStack"):
                message = f"{key}にNoneは指定できません" if value is None else ("AIFImageはnp.ndarray型である必要があります" if key == "AIFImage" else "focalStackはFocalStack型である必要があります")
            else:
                message = f"{key}はint型である必要があります"
            run("異常系テスト", key + "の" + repr(value), calcDepthMSE, dict(normal, **{key: value}), "TypeError: " + message)
    # 異常系テスト: 深度の数値・型の境界、座標の型・画像範囲を個別に検証する。
    for value in (0., -1., np.nan, np.inf, -np.inf, 1, True):
        message = ("TypeError: depthは浮動小数点スカラーである必要があります" if type(value) is not float
                   else "ValueError: depthは有限値である必要があります" if not np.isfinite(value)
                   else "ValueError: depthは0より大きい必要があります")
        run("異常系テスト", "深度の条件違反" + repr(value), calcDepthMSE, dict(normal, depth=value), message)
    for key, axis in (("y", "高さH"), ("x", "幅W")):
        for value in (-1, 2, True):
            message = f"TypeError: {key}はint型である必要があります" if value is True else f"ValueError: {key}は0以上画像の{axis}未満である必要があります"
            run("異常系テスト", key + "の条件違反" + repr(value), calcDepthMSE, dict(normal, **{key: value}), message)

    # 異常系テスト: 両画像の要素型・次元・全空軸・非有限値・値域を独立に検証する。
    for target in ("AIFImage", "focalStack.img"):
        array = base["AIFImage"] if target == "AIFImage" else stack.img
        shapeText = "(C, H, W)" if target == "AIFImage" else "(K, C, H, W)"
        cases = [("整数要素", array.astype(int), f"TypeError: {target}の要素は浮動小数点型である必要があります"),
                 ("次元違い", array[np.newaxis], f"ValueError: {target}は{shapeText}の形状である必要があります")]
        if target == "focalStack.img":
            cases += [("型違い", "不正", "TypeError: focalStack.imgはnp.ndarray型である必要があります")]
        for axis in range(array.ndim):
            shape = list(array.shape)
            shape[axis] = 0
            cases.append((f"空軸{axis}", np.empty(shape, dtype=float), f"ValueError: {target}の各軸は1以上である必要があります"))
        for value in (np.nan, np.inf, -np.inf, -0.1, 255.1):
            values = array.copy()
            values.flat[0] = value
            message = "要素は有限値である必要があります" if not np.isfinite(value) else "値は0以上255以下である必要があります"
            cases.append((str(value), values, f"ValueError: {target}の{message}"))
        for name, value, expected in cases:
            inputs = dict(normal, focalStack=makeStack())
            if target == "AIFImage":
                inputs[target] = value
            else:
                inputs["focalStack"].img = value
            run("異常系テスト", target + "の" + name, calcDepthMSE, inputs, expected)
    # 異常系テスト: C・H・Wそれぞれだけを不一致にする。
    for shape in ((1, 2, 2), (2, 1, 2), (2, 2, 1)):
        run("異常系テスト", "画像shape不一致" + str(shape), calcDepthMSE, dict(normal, AIFImage=np.ones(shape, dtype=float)),
            "ValueError: AIFImageのshapeはfocalStack.imgの(C, H, W)と一致する必要があります")
    # 異常系テスト: 光学スカラーは型・正値・有限性を1条件ずつ検証する。
    for key in ("focalLength", "apertureDiameter", "pixelSize"):
        for value in (None, "不正", 0., -0.1, np.nan, np.inf, -np.inf):
            inputs = dict(normal, focalStack=makeStack())
            setattr(inputs["focalStack"], key, value)
            message = (f"TypeError: focalStack.{key}はfloat型である必要があります" if value is None or isinstance(value, str)
                       else f"ValueError: focalStack.{key}は有限値である必要があります" if not np.isfinite(value)
                       else f"ValueError: focalStack.{key}は0より大きい必要があります")
            run("異常系テスト", key + "の" + repr(value), calcDepthMSE, inputs, message)
    # 異常系テスト: 合焦距離の型・個数・有限性・正値と焦点距離との関係を検証する。
    cases = [(None, "TypeError: focalStack.focusDistanceはnp.ndarray型である必要があります"),
             ("不正", "TypeError: focalStack.focusDistanceはnp.ndarray型である必要があります"),
             (np.array([1, 2]), "TypeError: focalStack.focusDistanceの要素は浮動小数点型である必要があります")]
    for array in (np.array([[1., 2.]]), np.array([1.]), np.array([], dtype=float)):
        cases.append((array, "ValueError: focalStack.focusDistanceは画像枚数Kに一致する(K,)の形状である必要があります"))
    for value in (np.nan, np.inf, -np.inf, 0., -1., 0.05, 0.025):
        message = ("要素は有限値である必要があります" if not np.isfinite(value) else "要素は0より大きい必要があります" if value <= 0
                   else "はfocalLengthより大きい必要があります")
        prefix = "focalStack.focusDistance" + ("の" if not message.startswith("は") else "")
        cases.append((np.array([value, 2.], dtype=float), "ValueError: " + prefix + message))
    for value, expected in cases:
        inputs = dict(normal, focalStack=makeStack())
        inputs["focalStack"].focusDistance = value
        run("異常系テスト", "合焦距離の条件違反" + str(value), calcDepthMSE, inputs, expected)

    print("\n集計")
    for category, count in counts.items():
        print(f"{category}: {count}/{count}件合格")
    total = sum(counts.values())
    print(f"全テスト合格: {total}/{total}")
