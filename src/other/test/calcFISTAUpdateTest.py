import inspect
import sys
from pathlib import Path
from pprint import pformat

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.modules.depthFromDefocus import FISTA, FocalStack, calcFISTAUpdate, optimizeAIFImage


def describe(value):
    # 表示だけを行い、対象へ渡す入力・戻り値は加工しない。
    if isinstance(value, np.ndarray):
        return {"型": "ndarray", "shape": value.shape, "要素型": str(value.dtype), "値": value.tolist()}
    if isinstance(value, FocalStack):
        return {key: describe(item) for key, item in vars(value).items()}
    if isinstance(value, tuple):
        return tuple(describe(item) for item in value)
    return value


def single(y=10., J=20., stepSize=0.5, A=1.):
    # 既知計算用の1画素・1チャネルの入力を準備する。
    return {"y": np.array([[[y]]], dtype=float), "A": np.array([[A]], dtype=float),
            "J": np.array([[[J]]], dtype=float), "stepSize": stepSize}


if __name__ == "__main__":
    counts = {"個別テスト": 0, "統合テスト": 0, "異常系テスト": 0}
    source, start = inspect.getsourcelines(calcFISTAUpdate)
    clipLine = start + next(i for i, line in enumerate(source) if line.strip().startswith("xNext[c] ="))

    def run(category, name, function, inputs, expected, intermediate=None):
        counts[category] += 1
        print(f"\n[{category} {counts[category]}] {name}")
        print(f"対象関数: {function.__name__}\n概要: {name}")
        print(f"入力: {pformat({key: describe(value) for key, value in inputs.items()})}")
        print(f"実行コード: {function.__name__}(**inputs)")
        print("期待条件: 型・shape・有限性・0<=出力<=255。数値はrtol=0、atol=1e-4。入力は完全保持し、出力とメモリ非共有。例外は型・日本語メッセージが一致")
        print(f"期待出力: {describe(expected)}")
        if intermediate is not None:
            print(f"中間値の期待出力: {pformat(intermediate)}")
        before = {key: value.copy() for key, value in inputs.items() if isinstance(value, np.ndarray)}
        original = pformat({key: describe(value) for key, value in inputs.items()})
        observed = []

        def trace(frame, event, argument):
            # 投影直前の実際の中間値を読むだけで、計算やローカル変数は変更しない。
            if frame.f_code is calcFISTAUpdate.__code__ and event == "line" and frame.f_lineno == clipLine:
                values = frame.f_locals
                observed.append({"c": values["c"], **{key: values[key].copy()
                                 for key in ("residual", "gradient", "candidate")}})
            return trace

        previous = sys.gettrace()
        try:
            try:
                if intermediate is not None:
                    sys.settrace(trace)
                actual = function(**inputs)
            except (TypeError, ValueError) as error:
                actual = f"{type(error).__name__}: {error}"
            finally:
                if intermediate is not None:
                    sys.settrace(previous)
            print(f"実際の出力: {describe(actual)}")
            if isinstance(expected, str):
                assert actual == expected
            else:
                image, goal = actual, expected
                if isinstance(expected, tuple):
                    assert type(actual) is tuple and len(actual) == 2
                    assert type(actual[1]) is int and actual[1] == expected[1]
                    image, goal = actual[0], expected[0]
                assert isinstance(image, np.ndarray) and image.shape == goal.shape
                assert np.issubdtype(image.dtype, np.floating)
                assert np.all(np.isfinite(image)) and np.all((0. <= image) & (image <= 255.))
                np.testing.assert_allclose(image, goal, rtol=0.0, atol=1e-4)
                for key, value in before.items():
                    assert not np.shares_memory(image, inputs[key])
            if intermediate is not None:
                print(f"中間値の実際の出力: {pformat([{key: describe(value) for key, value in item.items()} for item in observed])}")
                assert len(observed) == len(intermediate)
                for actualValues, goals in zip(observed, intermediate):
                    assert actualValues["c"] == goals["c"]
                    for key in ("residual", "gradient", "candidate"):
                        value = actualValues[key]
                        assert isinstance(value, np.ndarray) and value.shape == np.asarray(goals[key]).shape
                        assert np.issubdtype(value.dtype, np.floating) and np.all(np.isfinite(value))
                        np.testing.assert_allclose(value, goals[key], rtol=0.0, atol=1e-4)
            # 異常系も含め、各入力の型・shape・要素を実行前と完全一致で比較する。
            for key, value in before.items():
                assert type(inputs[key]) is type(value) and inputs[key].dtype == value.dtype
                np.testing.assert_array_equal(inputs[key], value)
            assert original == pformat({key: describe(value) for key, value in inputs.items()})
        except Exception:
            print("出力比較: 不一致\n結果: 不合格")
            raise
        print("出力比較: 一致\n結果: 合格")

    # 個別テスト1: y=10からJ=20へ1回の勾配更新で一致させる。
    run("個別テスト", "1画素の既知勾配更新", calcFISTAUpdate, single(), np.array([[[20.]]]))
    # 個別テスト2: 負の補助点を拒否せず、正しい勾配を適用する。
    run("個別テスト", "負の補助点を許容", calcFISTAUpdate, single(y=-10., J=0.), np.array([[[0.]]]))
    # 個別テスト3: 有限の候補400は上限255へ投影する。
    run("個別テスト", "候補400を上限255へ投影", calcFISTAUpdate,
        single(y=0., J=200., stepSize=1.), np.array([[[255.]]]))
    # 個別テスト4: 有限の候補-100は下限0へ投影する。
    run("個別テスト", "候補マイナス100を下限0へ投影", calcFISTAUpdate,
        single(y=100., J=0., stepSize=1.), np.array([[[0.]]]))
    # 個別テスト5: 異なる2チャネルがそれぞれ20と40になり、値が混ざらない。
    run("個別テスト", "2チャネルの既知出力", calcFISTAUpdate,
        {"y": np.array([[[10.]], [[30.]]]), "A": np.ones((1, 1), dtype=float),
         "J": np.array([[[20.]], [[40.]]]), "stepSize": 0.5}, np.array([[[20.]], [[40.]]]))
    # 個別テスト6: 非正方の4×2行列で転置方向・全中間値の型とshapeも確認する。
    base = {"y": np.array([[[1.], [2.]], [[3.], [4.]]]),
            "A": np.array([[1., 0.], [0., 1.], [1., 1.], [2., 1.]]),
            "J": np.array([[[2.], [1.], [4.], [5.]], [[2.], [5.], [6.], [9.]]]), "stepSize": 0.25}
    run("個別テスト", "4行2列カーネルと全中間値", calcFISTAUpdate, base,
        np.array([[[3.], [2.5]], [[1.], [3.5]]]),
        [{"c": 0, "residual": [[-1.], [1.], [-1.], [-1.]], "gradient": [[-8.], [-2.]], "candidate": [[3.], [2.5]]},
         {"c": 1, "residual": [[1.], [-1.], [1.], [1.]], "gradient": [[8.], [2.]], "candidate": [[1.], [3.5]]}])
    # 個別テスト7: 非連続のビューでも計算し、元配列とはメモリを共有しない。
    strided = np.arange(1, 5, dtype=float).reshape(2, 2, 1)[:, ::-1, :]
    desired = np.array([[[20.], [40.]], [[60.], [80.]]])
    run("個別テスト", "非連続入力とメモリ非共有", calcFISTAUpdate,
        {"y": strided, "A": np.eye(2, dtype=float), "J": desired, "stepSize": 0.5}, desired)
    # 個別テスト8: ゼロカーネルでは勾配0となり、範囲外の補助点だけを投影する。
    run("個別テスト", "ゼロカーネルと範囲外補助点", calcFISTAUpdate,
        {"y": np.array([[[-10.], [300.]]]), "A": np.zeros((1, 2), dtype=float),
         "J": np.zeros((1, 1, 1), dtype=float), "stepSize": 0.5}, np.array([[[0.], [255.]]]))
    # 個別テスト9: 0より大きい最小のfloat値を、正のstepSizeとして受理する。
    run("個別テスト", "正の極小ステップ", calcFISTAUpdate,
        single(stepSize=float(np.nextafter(0., 1.))), np.array([[[10.]]]))
    # 個別テスト10: カーネルには画像値の上限255を適用しない。
    run("個別テスト", "カーネル256を許容", calcFISTAUpdate, single(y=1., J=0., A=256.), np.array([[[0.]]]))

    # 統合テスト1: 実FISTAが本関数を3回呼び、更新値20と次回用4回を返す。
    run("統合テスト", "FISTAからの実勾配更新", FISTA,
        {"J": np.array([[[20.]]]), "I": np.array([[[10.]]]), "A": np.ones((1, 1)),
         "L": 2., "iterationTimes": 3, "iterationMagnification": 1.5}, (np.array([[[20.]]]), 4))
    # 統合テスト2: 2枚の対応画素の平均が、2チャネルの復元画像へ配置される。
    stack = FocalStack(np.arange(1, 9, dtype=float).reshape(2, 2, 1, 2),
                       0.05, np.array([1., 2.]), 0.01, 1.)
    run("統合テスト", "親での画像復元と次回回数", optimizeAIFImage,
        {"gaussianFullKernel": np.tile(np.eye(2), (2, 1)), "focalStack": stack,
         "AIFImage": np.array([[[9., 10.]], [[11., 12.]]]), "iterationTimes": 3},
        (np.array([[[3., 4.]], [[5., 6.]]]), 3))

    # 異常系テスト: 全引数のNoneと代表的な型違反を1項目ずつ直接入力する。
    for key in base:
        for value in (None, "不正"):
            message = (f"{key}にNoneは指定できません" if value is None else
                       "stepSizeは浮動小数点スカラーである必要があります" if key == "stepSize" else
                       f"{key}はnp.ndarray型である必要があります")
            run("異常系テスト", key + "の" + repr(value), calcFISTAUpdate,
                dict(base, **{key: value}), "TypeError: " + message)
    # 異常系テスト: 配列ごとの型・次元・各空軸・非有限値・確定した値域を確認する。
    for key in ("y", "A", "J"):
        array = base[key]
        dimensionMessage = ("Aは2次元配列である必要があります" if key == "A" else
                            f"{key}はチャネル軸付きの3次元配列である必要があります")
        cases = [("整数要素", array.astype(int), f"TypeError: {key}の要素は浮動小数点型である必要があります"),
                 ("次元", array[np.newaxis], "ValueError: " + dimensionMessage)]
        if key != "A":
            cases.append(("旧2次元", array[0], "ValueError: " + dimensionMessage))
        for axis in range(array.ndim):
            shape = list(array.shape)
            shape[axis] = 0
            cases.append((f"空軸{axis}", np.empty(shape, dtype=float), f"ValueError: {key}の各軸は1以上である必要があります"))
        values = (np.nan, np.inf, -np.inf) + (() if key == "y" else (-1.,)) + ((256.,) if key == "J" else ())
        for value in values:
            bad = array.copy()
            bad.flat[0] = value
            message = ("要素は有限値である必要があります" if not np.isfinite(value) else
                       "値は0以上である必要があります" if value < 0 else "値は255以下である必要があります")
            cases.append((repr(value), bad, f"ValueError: {key}の{message}"))
        for detail, value, expected in cases:
            run("異常系テスト", key + "の" + detail, calcFISTAUpdate, dict(base, **{key: value}), expected)
    # 異常系テスト: shape対応の各条件を、その他の条件を正常に保って検証する。
    for key, value, message in (
        ("y", np.ones((2, 2, 2)), "yの末尾軸は1である必要があります"),
        ("J", np.ones((2, 4, 2)), "Jの末尾軸は1である必要があります"),
        ("J", np.ones((1, 4, 1)), "yとJのチャネル数は一致する必要があります"),
        ("y", np.ones((2, 3, 1)), "yの画素数とAの列数は一致する必要があります"),
        ("J", np.ones((2, 3, 1)), "Jの連結画素数とAの行数は一致する必要があります"),
    ):
        run("異常系テスト", "shape対応: " + key + str(value.shape), calcFISTAUpdate,
            dict(base, **{key: value}), "ValueError: " + message)
    # 異常系テスト: stepSizeの正値・有限性・bool拒否を確認する。
    for value in (0., -1., np.nan, np.inf, -np.inf, True):
        message = ("TypeError: stepSizeは浮動小数点スカラーである必要があります" if value is True else
                   "ValueError: stepSizeは有限値である必要があります" if not np.isfinite(value) else
                   "ValueError: stepSizeは0より大きい必要があります")
        run("異常系テスト", "stepSizeの" + repr(value), calcFISTAUpdate, dict(base, stepSize=value), message)
    # 異常系テスト: 有限入力から実際に発生する非有限の途中値を、投影前に拒否する。
    for name, inputs in (
        ("residual", single(y=1e200, J=0., A=1e200)),
        ("gradient", single(y=1e100, J=0., A=1e200)),
        ("candidate", single(y=10., J=0., stepSize=1e308)),
    ):
        run("異常系テスト", name + "のオーバーフロー", calcFISTAUpdate, inputs,
            f"ValueError: {name}の要素は有限値である必要があります")

    for category, count in counts.items():
        print(f"{category}: {count}/{count}件合格")
    print(f"全体: {sum(counts.values())}/{sum(counts.values())}件合格")
