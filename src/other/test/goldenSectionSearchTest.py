import sys
from pathlib import Path
from pprint import pformat

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.modules.depthFromDefocus import FocalStack, calcDepthMSE, goldenSectionSearch, optimizeDepthMap


if __name__ == "__main__":
    counts = {"個別テスト": 0, "統合テスト": 0, "異常系テスト": 0}

    def makeStack():
        # 同点・初回停止は同一画像の実MSE=0で検証する。関数の差し替えはしない。
        return FocalStack(np.repeat(np.arange(1, 9, dtype=float).reshape(1, 2, 2, 2), 2, axis=0),
                          0.05, np.array([1., 2.], dtype=float), 0.01, 1.0)

    def describe(value):
        # 表示専用の変換で、実際に渡す配列・オブジェクトは変更しない。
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
        print("期待条件: 主関数とMSEはPython float、深度マップは浮動小数点配列。有限・探索区間内、既知値はrtol=0.0、atol=1e-4。例外は型と日本語メッセージが一致。入力保持")
        print(f"期待出力: {describe(expected)}")
        calls, state = [], []

        def trace(frame, event, argument):
            # 実関数の呼び出しと返却時の値を読むだけで、モックや書き換えは使用しない。
            if frame.f_code is calcDepthMSE.__code__ and event == "call":
                values = frame.f_locals
                assert values["AIFImage"] is inputs["AIFImage"]
                assert values["focalStack"] is inputs["focalStack"]
                assert (values["y"], values["x"]) == (inputs["y"], inputs["x"])
                calls.append(float(values["depth"]))
            if frame.f_code is goldenSectionSearch.__code__ and event == "return":
                state.append({key: frame.f_locals[key] for key in ("Z1", "Z2", "Z3", "Z4", "e3", "e4", "iterationCount")})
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
            else:
                if isinstance(expected, np.ndarray):
                    assert isinstance(actual, np.ndarray) and actual.shape == expected.shape
                    assert np.issubdtype(actual.dtype, np.floating)
                else:
                    assert type(actual) is float
                assert np.all(np.isfinite(actual))
                if function is goldenSectionSearch:
                    assert inputs["optNear"] <= actual <= inputs["optFar"]
                np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-4)
            if observe is True:
                # [1,2]では左点=1.381966...、右点=1.618033...、実MSEは双方0。
                print("中間値の期待出力: 評価深度=[1.381966011250105, 1.618033988749895]、反復回数=1、e3=e4=0、更新区間=[1,1.618033988749895]")
                print(f"中間値の実際の出力: 評価深度={calls}、終了時={state}")
                np.testing.assert_allclose(calls, [1.381966011250105, 1.618033988749895], rtol=0.0, atol=1e-4)
                assert len(state) == 1 and state[0]["iterationCount"] == 1
                assert state[0]["e3"] == state[0]["e4"] == 0.0
                assert state[0]["Z1"] == 1.0
                np.testing.assert_allclose(state[0]["Z2"], 1.618033988749895, rtol=0.0, atol=1e-4)
                left, right = calls
                assert 1.0 < left < right < 2.0
                np.testing.assert_allclose((2.0 - left) / (left - 1.0), 1.618033988749895, rtol=0.0, atol=1e-4)
            elif observe:
                print(f"中間値の期待条件: 反復回数={observe['count']}、e4<e3={observe['right']}、評価回数={2 * observe['count']}")
                print(f"中間値の実際の出力: 評価深度={calls}、終了時={state}")
                assert len(state) == 1 and state[0]["iterationCount"] == observe["count"]
                assert len(calls) == 2 * observe["count"]
                assert (state[0]["e4"] < state[0]["e3"]) == observe["right"]
                assert min(state[0]["e3"], state[0]["e4"]) > inputs["comvergenceTolerance"]
                assert actual == float(state[0]["Z4"] if observe["right"] else state[0]["Z3"])
            assert before == pformat({key: describe(value) for key, value in inputs.items()})
        except Exception:
            print("出力比較: 不一致\n結果: 不合格")
            raise
        print("出力比較: 一致\n結果: 合格")

    stack = makeStack()
    base = {"optNear": 1.0, "optFar": 2.0, "AIFImage": stack.img[0].copy(),
            "focalStack": stack, "y": 0, "x": 1}
    # 個別テスト1: 省略条件、同点の左点選択、初回終了と実際の呼び出し順を確認する。
    run("個別テスト", "同点時の左点・黄金比・初回終了", goldenSectionSearch, base, 1.381966011250105, True)
    # 個別テスト2: 末尾2条件を既定値で明示した場合も同じ深度になる。
    run("個別テスト", "既定条件の明示", goldenSectionSearch, dict(base, maxIteretionLim=100, comvergenceTolerance=0.01), 1.381966011250105)
    # 個別テスト3: MSE=0と閾値0が等しい場合も初回で終了する。
    run("個別テスト", "許容MSEと等値で停止", goldenSectionSearch, dict(base, comvergenceTolerance=0.0), 1.381966011250105, True)
    # 個別テスト4: 反復上限1は有効。MSE条件も満たすため上限単独の検証とは扱わない。
    run("個別テスト", "反復上限1の正常境界", goldenSectionSearch, dict(base, maxIteretionLim=1), 1.381966011250105, True)
    # 個別テスト5: 別の探索区間でも、深度を返してMSE=0を返さないことを確認する。
    run("個別テスト", "別区間の内部評価点", goldenSectionSearch, dict(base, optNear=4.9, optFar=5.1, y=1, x=0), 4.976393202250021)
    # 個別テスト6: 同一画像の実MSE=0とfloat契約を確認する。
    run("個別テスト", "calcDepthMSEの実計算", calcDepthMSE,
        {"depth": 1.5, "AIFImage": base["AIFImage"], "focalStack": stack, "y": 0, "x": 1}, 0.0)
    # 個別テスト7〜9: 1画素9をボケ生成し、入力0との差を実計算する。
    # 合焦距離2の遠方ではMSEが減少、近方では増加する。期待深度は黄金比の式で独立計算した。
    monotone = FocalStack(np.zeros((1, 1, 1, 1), dtype=float), 1.0, np.array([2.], dtype=float), 8.0, 0.25)
    realInputs = {"AIFImage": np.array([[[9.]]], dtype=float), "focalStack": monotone, "y": 0, "x": 0,
                  "comvergenceTolerance": 0.0}
    run("個別テスト", "右点が小さいMSE・Z4返却・上限単独停止", goldenSectionSearch,
        dict(realInputs, optNear=3.0, optFar=4.0, maxIteretionLim=1), 3.618033988749895, {"count": 1, "right": True})
    run("個別テスト", "左点が小さいMSE・Z3返却", goldenSectionSearch,
        dict(realInputs, optNear=1.1, optFar=1.4, maxIteretionLim=1), 1.2145898033750315, {"count": 1, "right": False})
    run("個別テスト", "更新区間で3回反復・最終評価点を返す", goldenSectionSearch,
        dict(realInputs, optNear=3.0, optFar=4.0, maxIteretionLim=3), 3.8541019662496847, {"count": 3, "right": True})
    # 統合テスト1: ゼロ画像でgridSearch()は[0.1,0.2]を返す。対応する左点を全画素へ格納する。
    zeroStack = FocalStack(np.zeros((1, 1, 2, 2), dtype=float), 0.05, np.array([1.], dtype=float), 0.01, 1.0)
    run("統合テスト", "深度更新から黄金分割探索と画素格納", optimizeDepthMap,
        {"AIFImage": zeroStack.img[0], "focalStack": zeroStack}, np.full((2, 2), 0.13819660112501053, dtype=float))

    # 異常系テスト1〜16: 全8引数へNoneと不適切な型1種類を直接渡す。
    normal = dict(base, maxIteretionLim=100, comvergenceTolerance=0.01)
    for key in normal:
        for value in (None, "不正"):
            if key in ("AIFImage", "focalStack"):
                message = f"{key}にNoneは指定できません" if value is None else ("AIFImageはnp.ndarray型である必要があります" if key == "AIFImage" else "focalStackはFocalStack型である必要があります")
            else:
                kind = "int" if key in ("y", "x", "maxIteretionLim") else "float"
                message = f"{key}は{kind}型である必要があります"
            run("異常系テスト", f"{key}の{value!r}", goldenSectionSearch, dict(normal, **{key: value}), "TypeError: " + message)
    # 異常系テスト: 区間・反復条件・座標の数値条件を1項目ずつ不正にする。
    cases = []
    for key, values, message in (
        ("optNear", [0., -1., 2., 3.], "探索区間は0 < optNear < optFarを満たす必要があります"),
        ("optFar", [0., -1., 1., 0.5], "探索区間は0 < optNear < optFarを満たす必要があります"),
        ("maxIteretionLim", [0, -1], "maxIteretionLimは1以上である必要があります"),
        ("comvergenceTolerance", [-0.1], "comvergenceToleranceは0以上である必要があります"),
        ("y", [-1, 2], "yは0以上画像の高さH未満である必要があります"),
        ("x", [-1, 2], "xは0以上画像の幅W未満である必要があります"),
    ):
        for value in values:
            cases.append((key, value, "ValueError: " + message))
    for key in ("optNear", "optFar", "comvergenceTolerance"):
        for value in (np.nan, np.inf, -np.inf):
            cases.append((key, value, f"ValueError: {key}は有限値である必要があります"))
    for key in ("y", "x", "maxIteretionLim"):
        cases.append((key, True, f"TypeError: {key}はint型である必要があります"))
    for key, value, expected in cases:
        run("異常系テスト", key + "の条件違反" + repr(value), goldenSectionSearch, dict(normal, **{key: value}), expected)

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
            run("異常系テスト", target + "の" + name, goldenSectionSearch, inputs, expected)
    # 異常系テスト: C・H・Wそれぞれだけを不一致にする。
    for shape in ((1, 2, 2), (2, 1, 2), (2, 2, 1)):
        run("異常系テスト", "画像shape不一致" + str(shape), goldenSectionSearch, dict(normal, AIFImage=np.ones(shape, dtype=float)),
            "ValueError: AIFImageのshapeはfocalStack.imgの(C, H, W)と一致する必要があります")
    # 異常系テスト: 光学スカラーは型・正値・有限性を1条件ずつ検証する。
    for key in ("focalLength", "apertureDiameter", "pixelSize"):
        for value in (None, "不正", 0., -0.1, np.nan, np.inf, -np.inf):
            inputs = dict(normal, focalStack=makeStack())
            setattr(inputs["focalStack"], key, value)
            message = (f"TypeError: focalStack.{key}はfloat型である必要があります" if value is None or isinstance(value, str)
                       else f"ValueError: focalStack.{key}は有限値である必要があります" if not np.isfinite(value)
                       else f"ValueError: focalStack.{key}は0より大きい必要があります")
            run("異常系テスト", key + "の" + repr(value), goldenSectionSearch, inputs, message)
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
        run("異常系テスト", "合焦距離の条件違反" + str(value), goldenSectionSearch, inputs, expected)

    print("\n未検証: 実画像の真の最適深度・深度推定精度。合格数に含めない")
    print("\n集計")
    for category, count in counts.items():
        print(f"{category}: {count}/{count}件合格")
    total = sum(counts.values())
    print(f"全テスト合格: {total}/{total}")
