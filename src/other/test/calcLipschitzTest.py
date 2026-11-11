import inspect
import sys
from pathlib import Path
from pprint import pformat

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.modules.depthFromDefocus import FISTA, FocalStack, calcLipschitz, optimizeAIFImage


def describe(value):
    # 表示専用に全要素・shapeを記録する。実際の入力や出力は変更しない。
    if isinstance(value, FocalStack):
        return {key: describe(item) for key, item in vars(value).items()}
    if isinstance(value, np.ndarray):
        return {"shape": value.shape, "要素型": str(value.dtype), "値": value.tolist()}
    return value


if __name__ == "__main__":
    counts = {"個別テスト": 0, "統合テスト": 0, "異常系テスト": 0}
    source, startLine = inspect.getsourcelines(calcLipschitz)
    gramLine = startLine + next(i for i, line in enumerate(source) if line.strip() == "gramMatrix = A.T @ A")
    loopLine = startLine + next(i for i, line in enumerate(source) if line.strip() == "for _ in range(powerIterationTimes):")

    def run(category, name, function, inputs, expected, observe=False):
        counts[category] += 1
        print(f"\n[{category} {counts[category]}] {name}")
        print(f"対象関数: {function.__name__}\n概要: {name}")
        original = pformat({key: describe(value) for key, value in inputs.items()})
        print(f"入力: {original}\n実行コード: {function.__name__}(**inputs)")
        print("期待条件: Python float・有限・正値、rtol=0.0、atol=1e-4。例外は型と日本語メッセージが一致。入力保持")
        print(f"期待出力: {describe(expected)}")
        observed = {"gram計算回数": 0, "初期v": None, "反復後": [], "返却時": None, "FISTA入力": None}

        def trace(frame, event, argument):
            # 実行中の値を読むだけの観測。演算、関数、引数、戻り値を差し替えない。
            if frame.f_code is calcLipschitz.__code__:
                values = frame.f_locals
                if event == "line" and frame.f_lineno == gramLine:
                    observed["gram計算回数"] += 1
                if event == "line" and frame.f_lineno == loopLine:
                    if "wNorm" not in values:
                        observed["初期v"] = values["v"].copy()
                    else:
                        observed["反復後"].append({key: values[key].copy() for key in ("gramMatrix", "v", "w")})
                if event == "return":
                    observed["返却時"] = {key: values[key] for key in ("maxEigenvalue", "L")}
            if frame.f_code is FISTA.__code__ and event == "call":
                observed["FISTA入力"] = frame.f_locals["L"]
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
                np.testing.assert_allclose(image, goal, rtol=0.0, atol=1e-4)
            else:
                assert type(actual) is float and np.isfinite(actual) and actual > 0.0
                np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-4)
            if observe:
                print("内部値の期待条件: Gram計算1回、初期v=[0.5,0.5]、100反復、各vのL2ノルム1、Gram=(2,2)・v,w=(2,)、L=2*固有値")
                print(f"Gram計算回数: {observed['gram計算回数']}、初期v: {observed['初期v']}、反復回数: {len(observed['反復後'])}")
                print(f"各反復のvのL2ノルム: {[float(np.linalg.norm(item['v'])) for item in observed['反復後']]}")
                print(f"返却時の固有値とL: {observed['返却時']}、FISTAへ渡ったL: {observed['FISTA入力']}")
                assert observed["gram計算回数"] == 1 and len(observed["反復後"]) == 100
                np.testing.assert_array_equal(observed["初期v"], np.array([0.5, 0.5], dtype=float))
                for item in observed["反復後"]:
                    assert item["gramMatrix"].shape == (2, 2)
                    assert item["v"].shape == (2,) and item["w"].shape == (2,)
                    assert all(np.issubdtype(value.dtype, np.floating) for value in item.values())
                    np.testing.assert_allclose(np.linalg.norm(item["v"]), 1.0, rtol=0.0, atol=1e-4)
                    np.testing.assert_array_equal(item["gramMatrix"], np.eye(2, dtype=float) * 2)
                np.testing.assert_allclose(observed["返却時"]["L"],
                                           2 * observed["返却時"]["maxEigenvalue"], rtol=0.0, atol=1e-4)
                assert type(observed["返却時"]["L"]) is float
                if function is optimizeAIFImage:
                    np.testing.assert_allclose(observed["FISTA入力"], 4.0, rtol=0.0, atol=1e-4)
            assert original == pformat({key: describe(value) for key, value in inputs.items()})
        except Exception:
            print("出力比較: 不一致\n結果: 不合格")
            raise
        print("出力比較: 一致\n結果: 合格")

    identity = np.eye(2, dtype=float)
    stacked = np.tile(identity, (2, 1))
    # 個別テスト1: 単位行列の最大固有値1からL=2を確認する。
    run("個別テスト", "2×2単位行列", calcLipschitz,
        {"gaussianFullKernel": identity, "powerIterationTimes": 100}, 2.0)
    # 個別テスト2: Gram=2IでL=4。各反復の正規化・型・shapeを読み取り専用で観測する。
    run("個別テスト", "4×2行列と反復の不変条件", calcLipschitz,
        {"gaussianFullKernel": stacked, "powerIterationTimes": 100}, 4.0, observe=True)
    # 個別テスト3: 最小サイズ・最小反復回数では[[1]]からL=2になる。
    run("個別テスト", "1画素と反復1回", calcLipschitz,
        {"gaussianFullKernel": np.array([[1.]], dtype=float), "powerIterationTimes": 1}, 2.0)
    # 個別テスト4: [[3]]のGramは[[9]]なのでL=18になる。
    run("個別テスト", "スカラー行列の既知値", calcLipschitz,
        {"gaussianFullKernel": np.array([[3.]], dtype=float), "powerIterationTimes": 1}, 18.0)
    diagonal = np.diag(np.array([2., 1.], dtype=float))
    # 個別テスト5: 1反復後のv=[4,1]/sqrt(17)からL=130/17になる。
    run("個別テスト", "1回のべき乗法の既知値", calcLipschitz,
        {"gaussianFullKernel": diagonal, "powerIterationTimes": 1}, 130 / 17)
    # 個別テスト6: 2反復後のv=[16,1]/sqrt(257)からL=2050/257になる。
    run("個別テスト", "指定反復回数2の既知値", calcLipschitz,
        {"gaussianFullKernel": diagonal, "powerIterationTimes": 2}, 2050 / 257)
    # 個別テスト7: 同じ行列の100反復では最大固有値4へ収束しL≈8になる。
    run("個別テスト", "対角成分が異なる行列", calcLipschitz,
        {"gaussianFullKernel": diagonal, "powerIterationTimes": 100}, 8.0)
    # 個別テスト8: Gram=[[1,2],[2,5]]の最大固有値は3+2sqrt(2)。
    run("個別テスト", "非対角Gramの既知固有値", calcLipschitz,
        {"gaussianFullKernel": np.array([[1., 2.], [0., 1.]], dtype=float), "powerIterationTimes": 100},
        11.65685424949238)

    # 統合テスト1: 実親関数から行列・反復条件を受け、算出L=4がFISTAへ渡ることを確認する。
    images = np.arange(1, 9, dtype=float).reshape(2, 2, 1, 2)
    stack = FocalStack(images, 0.05, np.array([1., 2.], dtype=float), 0.01, 1.0)
    initial = np.array([[[9., 10.]], [[11., 12.]]], dtype=float)
    run("統合テスト", "実Lの計算からFISTA第4引数への接続", optimizeAIFImage,
        {"gaussianFullKernel": stacked, "focalStack": stack, "AIFImage": initial, "iterationTimes": 200},
        (np.array([[[3., 4.]], [[5., 6.]]]), 210), observe=True)

    # 異常系テスト: 行列のNone・型・要素型・次元・空軸・数値条件を個別に不正にする。
    cases = [("None", None, "TypeError: gaussianFullKernelにNoneは指定できません"),
             ("不適切な型", "不正", "TypeError: gaussianFullKernelはnp.ndarray型である必要があります"),
             ("整数要素", identity.astype(int), "TypeError: gaussianFullKernelの要素は浮動小数点型である必要があります")]
    for shape in ((2,), (1, 2, 2)):
        cases.append(("次元" + str(shape), np.ones(shape, dtype=float), "ValueError: gaussianFullKernelは2次元配列である必要があります"))
    for shape in ((0, 1), (1, 0)):
        cases.append(("空軸" + str(shape), np.empty(shape, dtype=float), "ValueError: gaussianFullKernelの行数と列数は1以上である必要があります"))
    for value in (np.nan, np.inf, -np.inf, -1.):
        array = identity.copy()
        array[0, 0] = value
        message = "要素は有限値である必要があります" if not np.isfinite(value) else "値は0以上である必要があります"
        cases.append((repr(value), array, "ValueError: gaussianFullKernelの" + message))
    for name, array, expected in cases:
        run("異常系テスト", "カーネルの" + name, calcLipschitz,
            {"gaussianFullKernel": array, "powerIterationTimes": 100}, expected)

    # 異常系テスト: None、代表型違反、bool、0・負の反復回数を独立に確認する。
    for value in (None, "不正", True, 0, -1):
        message = ("TypeError: powerIterationTimesにNoneは指定できません" if value is None else
                   "TypeError: powerIterationTimesはint型である必要があります" if type(value) is not int else
                   "ValueError: powerIterationTimesは1以上である必要があります")
        run("異常系テスト", "反復回数の" + repr(value), calcLipschitz,
            {"gaussianFullKernel": identity, "powerIterationTimes": value}, message)

    # 異常系テスト: 入力は有限だが、実演算でゼロノルム・非有限値になるケースを確認する。
    for name, array, expected in (
        ("ゼロ行列", np.zeros((2, 2), dtype=float), "ValueError: wNormは0より大きい必要があります"),
        ("極小値のアンダーフロー", np.array([[1e-200]], dtype=float), "ValueError: wNormは0より大きい必要があります"),
        ("Gramのオーバーフロー", np.array([[1e200]], dtype=float), "ValueError: gramMatrixの要素は有限値である必要があります"),
        ("L2ノルムのオーバーフロー", np.array([[1e100]], dtype=float), "ValueError: wNormは有限値である必要があります"),
    ):
        run("異常系テスト", name, calcLipschitz,
            {"gaussianFullKernel": array, "powerIterationTimes": 100}, expected)

    print("\n未検証: 任意の画像での最適化精度・収束。小規模な勾配・投影の計算は専用テストで確認する")
    for category, count in counts.items():
        print(f"{category}: {count}/{count}件合格")
    print(f"全体: {sum(counts.values())}/{sum(counts.values())}件合格")
