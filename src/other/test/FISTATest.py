import inspect
import sys
from pathlib import Path
from pprint import pformat

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.modules.depthFromDefocus import FISTA, FocalStack, calcFISTAUpdate, optimizeAIFImage


def makeInputs(iterations=3, magnification=1.5):
    # 実関数へ直接渡す、空でない内部行列を準備する。
    return {"J": np.array([[[1.], [2.], [5.], [6.]], [[3.], [4.], [7.], [8.]]], dtype=float),
            "I": np.array([[[9.], [10.]], [[11.], [12.]]], dtype=float),
            "A": np.tile(np.eye(2, dtype=float), (2, 1)), "L": 4.0,
            "iterationTimes": iterations, "iterationMagnification": magnification}


def describe(value):
    if isinstance(value, FocalStack):
        return {key: describe(item) for key, item in vars(value).items()}
    if isinstance(value, np.ndarray):
        return {"shape": value.shape, "要素型": str(value.dtype), "値": value.tolist()}
    if isinstance(value, tuple):
        return tuple(describe(item) for item in value)
    return value


def contract(value):
    # 入力内容の変更は許されるため、宣言型とshapeだけを保持条件として検証する。
    if isinstance(value, FocalStack):
        return (type(value), {key: contract(item) for key, item in vars(value).items()})
    if isinstance(value, np.ndarray):
        return (type(value), value.shape, np.issubdtype(value.dtype, np.floating))
    return type(value)


if __name__ == "__main__":
    counts = {"個別テスト": 0, "統合テスト": 0, "異常系テスト": 0}
    source, start = inspect.getsourcelines(FISTA)
    updateLine = start + next(i for i, line in enumerate(source) if line.strip() == "xCurrent = xNext")
    channelLine = start + next(i for i, line in enumerate(source) if line.strip().startswith("yNext[c] ="))

    def run(category, name, function, inputs, expected, observe=False, trajectory=None):
        counts[category] += 1
        print(f"\n[{category} {counts[category]}] {name}")
        print(f"対象関数: {function.__name__}\n概要: {name}")
        print(f"入力: {pformat({key: describe(value) for key, value in inputs.items()})}")
        print(f"実行コード: {function.__name__}(**inputs)")
        print("期待条件: 浮動小数点配列の型・shape・有限性・0〜255、次回回数のint・切り捨て、例外型と日本語メッセージ。数値はrtol=0、atol=1e-4")
        print(f"期待出力: {describe(expected)}")
        before = {key: contract(value) for key, value in inputs.items()}
        records = []
        calls = []
        visitedChannels = []

        def trace(frame, event, argument):
            # 読み取り専用で実補助関数の引数と、状態更新直前の前回解・次回解を観測する。
            if frame.f_code is calcFISTAUpdate.__code__ and event == "call":
                calls.append({key: value.copy() if isinstance(value, np.ndarray) else value
                              for key, value in frame.f_locals.items()})
            if frame.f_code is FISTA.__code__ and event == "line" and frame.f_lineno == updateLine:
                records.append({key: frame.f_locals[key].copy() if isinstance(frame.f_locals[key], np.ndarray)
                                else frame.f_locals[key] for key in ("xCurrent", "xNext", "yNext", "t", "tNext")})
            if frame.f_code is FISTA.__code__ and event == "line" and frame.f_lineno == channelLine:
                visitedChannels.append(frame.f_locals["c"])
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
                image = actual[0] if isinstance(expected, tuple) else actual
                goal = expected[0] if isinstance(expected, tuple) else expected
                if isinstance(expected, tuple):
                    assert type(actual) is tuple and len(actual) == 2
                    assert type(actual[1]) is int and actual[1] == expected[1]
                assert isinstance(image, np.ndarray) and image.shape == goal.shape
                assert np.issubdtype(image.dtype, np.floating)
                assert np.all(np.isfinite(image)) and np.all((0. <= image) & (image <= 255.))
                np.testing.assert_allclose(image, goal, rtol=0.0, atol=1e-4)
            if observe:
                expectedCount = inputs["iterationTimes"]
                channelCount = inputs["I"].shape[0] if function is FISTA else inputs["AIFImage"].shape[0]
                print(f"更新呼び出し回数: 期待={expectedCount}、実際={len(calls)}")
                print("加速係数の先頭3個の期待値: [1.618033988749895, 2.193527085331054, 2.749791340120445]")
                print(f"加速係数の実際値: {[record['tNext'] for record in records]}")
                print(f"最初の更新引数: {describe(calls[0]['y'])}, stepSize={calls[0]['stepSize']}")
                print(f"状態更新直前の初回の前回解: {describe(records[0]['xCurrent'])}")
                assert len(calls) == expectedCount and len(records) == expectedCount
                initial = inputs["I"] if function is FISTA else inputs["AIFImage"].reshape(channelCount, 2, 1)
                expectedJ = inputs["J"] if function is FISTA else inputs["focalStack"].allImg.reshape(channelCount, 4, 1)
                np.testing.assert_array_equal(calls[0]["y"], initial)
                np.testing.assert_array_equal(records[0]["xCurrent"], initial)
                # 全チャネルをまとめて更新し、共通の加速状態を1回だけ初期化する。
                np.testing.assert_array_equal(calls[0]["J"], expectedJ)
                assert records[0]["t"] == 1.0
                expectedChannels = list(range(channelCount)) * expectedCount
                print(f"補助点更新のチャネル順: 期待={expectedChannels}、実際={visitedChannels}")
                assert visitedChannels == expectedChannels
                for i, (call, record) in enumerate(zip(calls, records)):
                    assert all(record[key].shape == initial.shape for key in ("xCurrent", "xNext", "yNext"))
                    assert all(np.issubdtype(record[key].dtype, np.floating) for key in ("xCurrent", "xNext", "yNext"))
                    assert all(np.all(np.isfinite(record[key])) for key in record)
                    expectedStep = 1.0 / inputs["L"] if function is FISTA else 0.25
                    np.testing.assert_allclose(call["stepSize"], expectedStep, rtol=0.0, atol=1e-4)
                    np.testing.assert_array_equal(call["J"], expectedJ)
                    np.testing.assert_array_equal(call["A"], inputs.get("A", inputs.get("gaussianFullKernel")))
                    expectedY = trajectory[i] if trajectory is not None else goal.reshape(initial.shape)
                    print(f"反復{i + 1}の補助点: 期待={expectedY.tolist()}、実際={record['yNext'].tolist()}")
                    np.testing.assert_allclose(record["yNext"], expectedY, rtol=0.0, atol=1e-4)
                np.testing.assert_allclose([record["tNext"] for record in records[:min(3, expectedCount)]],
                    [1.618033988749895, 2.193527085331054, 2.749791340120445][:min(3, expectedCount)],
                    rtol=0.0, atol=1e-4)
            assert before == {key: contract(value) for key, value in inputs.items()}
        except Exception:
            print("出力比較: 不一致\n結果: 不合格")
            raise
        print("出力比較: 一致\n結果: 合格")
        return actual

    # 個別テスト1: 3回更新して、3*1.5を切り捨てた4を次回用として返す。
    base = makeInputs()
    # Aは2枚分の単位行列なので、対応画素の平均[3,4]・[5,6]が最適解となる。
    meanImage = np.array([[[3.], [4.]], [[5.], [6.]]])
    run("個別テスト", "3回の状態更新と次回用4回", FISTA, base, (meanImage, 4), True)
    # 個別テスト2: 1回*1.05の切り捨ては1。必ず増えるような補正をしない。
    run("個別テスト", "最小反復回数と切り捨て", FISTA, makeInputs(1, 1.05), (meanImage, 1), True)
    # 個別テスト3: 今回200回だけ実行し、210回は次回用として返す。
    first = run("個別テスト", "200回更新・次回210回", FISTA, makeInputs(200, 1.05), (meanImage, 210), True)
    # 個別テスト4: 前回の返却回数を実際に入力し、210回更新して220を返す。
    second = run("個別テスト", "返却210回を次回入力・次回220回", FISTA, makeInputs(first[1], 1.05), (meanImage, 220), True)
    # 個別テスト5: 続けて220回を渡し、次回231回を返す。
    run("個別テスト", "返却220回を次回入力・次回231回", FISTA, makeInputs(second[1], 1.05), (meanImage, 231))
    # 個別テスト6: 単一画素の画像0・255を正常な値域境界として入力する。
    run("個別テスト", "1画素の値域境界", FISTA,
        {"J": np.array([[[255.]]], dtype=float), "I": np.array([[[0.]]], dtype=float),
         "A": np.array([[1.]], dtype=float), "L": 2.0, "iterationTimes": 1, "iterationMagnification": 1.5},
        (np.array([[[255.]]]), 1))
    # 個別テスト7: AからLを再計算せず、渡された正のLを使用する。
    run("個別テスト", "ゼロカーネルと指定L", FISTA, dict(base, A=np.zeros((4, 2), dtype=float)),
        (base["I"].copy(), 4))
    # 個別テスト8: 1より僅かに大きい倍率でも切り捨てを許可する。
    run("個別テスト", "倍率の正常な下側境界", FISTA,
        makeInputs(3, float(np.nextafter(1., 2.))), (meanImage, 3))
    # 個別テスト9: 範囲外の補助点でも、勾配更新後の値1を正しく返す。
    run("個別テスト", "calcFISTAUpdateの範囲外補助点", calcFISTAUpdate,
        {"y": np.array([[[-10.], [300.]], [[20.], [40.]]], dtype=float), "A": np.eye(2, dtype=float),
         "J": np.ones((2, 2, 1), dtype=float), "stepSize": 0.5}, np.ones((2, 2, 1), dtype=float))

    # 個別テスト10: 3チャネルでも今回3回・次回4回であり、倍率を累積適用しない。
    threeChannels = dict(base, J=np.arange(1, 13, dtype=float).reshape(3, 4, 1),
                         I=np.arange(9, 15, dtype=float).reshape(3, 2, 1))
    run("個別テスト", "3チャネルでも共通の反復回数", FISTA, threeChannels,
        (np.array([[[2.], [3.]], [[6.], [7.]], [[10.], [11.]]]), 4), True)

    # 個別テスト11: 対角カーネルで3回の非自明な加速を確認する。
    # 期待値は実装と独立にDecimal精度60桁で計算した固定値で、実行時には再計算しない。
    run("個別テスト", "非自明な加速軌跡とチャネル分離", FISTA,
        {"J": np.array([[[2.], [8.]], [[4.], [16.]]]), "I": np.zeros((2, 2, 1)),
         "A": np.diag([1., 2.]), "L": 8., "iterationTimes": 3, "iterationMagnification": 1.5},
        (np.array([[[1.2354931789414965], [4.]], [[2.470986357882993], [8.]]]), 4), True,
        [np.array([[[0.5], [4.]], [[1.], [8.]]]),
         np.array([[[0.9806575719219953], [4.]], [[1.9613151438439906], [8.]]]),
         np.array([[[1.391962641502581], [4.]], [[2.783925283005162], [8.]]])])
    # 個別テスト12: 加速用補助点は255超過を保持し、解だけを255へ投影する。
    run("個別テスト", "範囲外補助点の非クリッピング", FISTA,
        {"J": np.array([[[255.]]]), "I": np.zeros((1, 1, 1)), "A": np.ones((1, 1)),
         "L": 4., "iterationTimes": 5, "iterationMagnification": 1.5},
        (np.array([[[255.]]]), 7), True,
        [np.array([[[value]]]) for value in
         (127.5, 209.2117872267392, 249.8390993702925, 263.2073971803018, 256.5451184115596)])

    # 統合テスト1: 実親関数で画像復元し、次回用回数とともに返す。
    stack = FocalStack(np.arange(1, 9, dtype=float).reshape(2, 2, 1, 2),
                       0.05, np.array([1., 2.], dtype=float), 0.01, 1.0)
    run("統合テスト", "親からの今回回数・更新画像・次回回数", optimizeAIFImage,
        {"gaussianFullKernel": base["A"], "focalStack": stack,
         "AIFImage": np.array([[[9., 10.]], [[11., 12.]]], dtype=float), "iterationTimes": 3},
        (meanImage.reshape(2, 1, 2), 3), True)

    # 異常系テスト: 全引数のNoneと代表的な型違反を独立に確認する。
    for key in base:
        for value in (None, "不正"):
            message = (f"{key}にNoneは指定できません" if value is None else
                       f"{key}はnp.ndarray型である必要があります" if key in ("J", "I", "A") else
                       "iterationTimesはint型である必要があります" if key == "iterationTimes" else
                       f"{key}は浮動小数点スカラーである必要があります")
            run("異常系テスト", key + "の" + repr(value), FISTA, dict(base, **{key: value}), "TypeError: " + message)
    # 異常系テスト: 各行列の型・次元・空軸・非有限値・値域を1項目ずつ違反させる。
    for key in ("J", "I", "A"):
        array = base[key]
        dimensionMessage = ("Aは2次元配列である必要があります" if key == "A" else
                            f"{key}はチャネル軸付きの3次元配列である必要があります")
        cases = [("整数要素", array.astype(int), f"TypeError: {key}の要素は浮動小数点型である必要があります"),
                 ("次元", array[np.newaxis], "ValueError: " + dimensionMessage)]
        if key != "A":
            cases.append(("旧2次元入力", array[0], "ValueError: " + dimensionMessage))
        for axis in range(array.ndim):
            shape = list(array.shape)
            shape[axis] = 0
            cases.append((f"空軸{axis}", np.empty(shape, dtype=float), f"ValueError: {key}の各軸は1以上である必要があります"))
        for value in (np.nan, np.inf, -np.inf, -1.) + (() if key == "A" else (256.,)):
            values = array.copy()
            values.flat[0] = value
            message = ("要素は有限値である必要があります" if not np.isfinite(value) else
                       "値は0以上である必要があります" if value < 0 else "値は255以下である必要があります")
            cases.append((repr(value), values, f"ValueError: {key}の{message}"))
        for detail, values, expected in cases:
            run("異常系テスト", key + "の" + detail, FISTA, dict(base, **{key: values}), expected)
    # 異常系テスト: 対応するチャネル数・行数・列数の不一致を確認する。
    for key, values, message in (
        ("J", np.ones((2, 4, 2), dtype=float), "Jの末尾軸は1である必要があります"),
        ("I", np.ones((2, 2, 2), dtype=float), "Iの末尾軸は1である必要があります"),
        ("J", np.ones((1, 4, 1), dtype=float), "JとIのチャネル数は一致する必要があります"),
        ("I", np.ones((2, 3, 1), dtype=float), "Iの画素数とAの列数は一致する必要があります"),
        ("J", np.ones((2, 3, 1), dtype=float), "Jの連結画素数とAの行数は一致する必要があります"),
    ):
        run("異常系テスト", "shape対応の違反: " + key, FISTA, dict(base, **{key: values}), "ValueError: " + message)
    # 異常系テスト: スカラーの有限性・下限・反復回数の型を確認する。
    for key, values in (("L", (0., -1., np.nan, np.inf, -np.inf)),
                        ("iterationMagnification", (1., 0.5, 0., -1., np.nan, np.inf, -np.inf))):
        for value in values:
            message = (f"{key}は有限値である必要があります" if not np.isfinite(value) else
                       "Lは0より大きい必要があります" if key == "L" else "iterationMagnificationは1より大きい必要があります")
            run("異常系テスト", key + "の" + repr(value), FISTA, dict(base, **{key: value}), "ValueError: " + message)
    for value in (0, -1, True):
        message = ("TypeError: iterationTimesはint型である必要があります" if value is True else
                   "ValueError: iterationTimesは1以上である必要があります")
        run("異常系テスト", "iterationTimesの" + repr(value), FISTA, dict(base, iterationTimes=value), message)
    # 異常系テスト: 有限な極小Lの逆数と、有限な倍率を掛けた積の非有限性を検証する。
    run("異常系テスト", "ステップサイズのオーバーフロー", FISTA,
        dict(base, L=float(np.nextafter(0., 1.))), "ValueError: stepSizeは有限値である必要があります")
    run("異常系テスト", "次回用回数の積のオーバーフロー", FISTA,
        makeInputs(2, float(np.finfo(float).max)), "ValueError: 反復回数と倍率の積は有限値である必要があります")

    # 異常系テスト: 有限な入力から実勾配が非有限になる場合も、例外を伝播する。
    run("異常系テスト", "実勾配のオーバーフローが伝播", FISTA,
        {"J": np.zeros((1, 1, 1)), "I": np.ones((1, 1, 1)), "A": np.array([[1e200]]),
         "L": 1., "iterationTimes": 1, "iterationMagnification": 1.5},
        "ValueError: gradientの要素は有限値である必要があります")

    print("\n未検証: 任意の入力での最適化精度・収束と実画像の推定精度。特定の小規模な既知解・加速軌跡とは区別する")
    for category, count in counts.items():
        print(f"{category}: {count}/{count}件合格")
    print(f"全体: {sum(counts.values())}/{sum(counts.values())}件合格")
