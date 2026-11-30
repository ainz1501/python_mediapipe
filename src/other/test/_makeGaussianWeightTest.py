import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.modules.depthFromDefocus import _makeGaussianWeight, calcGaussianWeightedSharpness


if __name__ == "__main__":
    counts = {"個別テスト": 0, "統合テスト": 0, "異常系テスト": 0}
    ATOL = 1e-4
    np.set_printoptions(precision=17, threshold=sys.maxsize)

    def start(category, target, name, values, expected, code):
        counts[category] += 1
        print(f"\n[{category} {counts[category]}] {name}")
        print(f"対象関数: {target}")
        print(f"概要: {name}について実関数の出力を既知出力と比較する")
        print(f"入力: {values!r}")
        print(f"実行コード: {code}")
        print(f"期待出力: {expected!r}")

    def compare(actual, expected):
        # 配列を加工せず、型・形状・有限性・非負性と固定の期待値を確認する。
        print(f"実際の出力: {actual!r}")
        assert isinstance(actual, np.ndarray)
        assert np.issubdtype(actual.dtype, np.floating)
        assert actual.shape == expected.shape
        assert np.all(np.isfinite(actual)) and np.all(actual >= 0.0)
        print(f"絶対誤差: {np.abs(actual - expected)!r}")
        print(f"最大絶対誤差: {float(np.max(np.abs(actual - expected))):.17g}")
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=ATOL)

    # 個別テスト1: 2*muが整数の場合は半径を増やさず、3×3既知出力と比較する。
    # 個別テスト2: mu=0.15では四捨五入と異なり半径1となることを確認する。
    # 個別テスト3: mu=0.24でも半径1となり、中心以外も正となることを確認する。
    # 個別テスト4: 整数境界の直前mu=0.49を半径1へ切り上げることを確認する。
    # 個別テスト5: 指数計算結果が0になることを許容する。
    # 個別テスト6: muの二乗が0へ丸まる極小値でも中心重み1となるか確認する。
    delta = np.array([[0., 0., 0.], [0., 1., 0.], [0., 0., 0.]])
    normalCases = [
        ("整数半径・3×3の既知重み", 0.5, np.array([
            [0.011343736558495073, 0.0838195058022106, 0.011343736558495073],
            [0.0838195058022106, 0.6193470305571773, 0.0838195058022106],
            [0.011343736558495073, 0.0838195058022106, 0.011343736558495073],
        ])),
        ("mu=0.15の切り上げ", 0.15, np.array([
            [4.989109388337478e-20, 2.2336314342075206e-10, 4.989109388337478e-20],
            [2.2336314342075206e-10, 0.9999999991065475, 2.2336314342075206e-10],
            [4.989109388337478e-20, 2.2336314342075206e-10, 4.989109388337478e-20],
        ])),
        ("mu=0.24の切り上げ", 0.24, np.array([
            [2.883169821940418e-08, 0.00016974133017950727, 2.883169821940418e-08],
            [0.00016974133017950727, 0.9993209193524891, 0.00016974133017950727],
            [2.883169821940418e-08, 0.00016974133017950727, 2.883169821940418e-08],
        ])),
        ("整数境界の直前", 0.49, np.array([
            [0.009951716754547264, 0.07985485814902914, 0.009951716754547264],
            [0.07985485814902914, 0.6407737003856944, 0.07985485814902914],
            [0.009951716754547264, 0.07985485814902914, 0.009951716754547264],
        ])),
        ("指数計算のアンダーフロー", 0.01, delta),
        ("極小の有限mu", 1e-200, delta),
    ]
    for name, mu, expected in normalCases:
        start("個別テスト", "_makeGaussianWeight", name,
              {"mu": mu}, expected,
              f"actual = _makeGaussianWeight({mu!r})")
        print(f"期待条件: 浮動小数点配列、有限かつ非負、総和1、対称、中心最大、rtol=0、atol={ATOL}")
        try:
            actual = _makeGaussianWeight(mu)
            compare(actual, expected)
            if mu in (0.15, 0.24):
                assert np.all(actual > 0.0)
            # 総和、上下左右の対称性、等距離点、中心最大を数値で検証する。
            np.testing.assert_allclose(actual.sum(), 1.0, rtol=0.0, atol=ATOL)
            np.testing.assert_allclose(actual, actual[::-1, :], rtol=0.0, atol=ATOL)
            np.testing.assert_allclose(actual, actual[:, ::-1], rtol=0.0, atol=ATOL)
            np.testing.assert_allclose(actual, actual.T, rtol=0.0, atol=ATOL)
            assert actual[1, 1] == actual.max()
        except Exception:
            print("結果: 不合格")
            raise
        print("出力比較: 許容誤差内")
        print("結果: 合格")

    # 統合テスト1: 実際の集約関数から既定の重み生成を呼び出し、境界処理を確認する。
    values = np.array([[1.0]])
    expected = np.array([[0.0010249605261629328]])
    start("統合テスト", "calcGaussianWeightedSharpness", "1画素画像の重み付き集約",
          values, expected, "actual = calcGaussianWeightedSharpness(values)")
    print(f"期待条件: shape=(1,1)、画像外の寄与0、既定カーネルの中心重み、rtol=0、atol={ATOL}")
    try:
        compare(calcGaussianWeightedSharpness(values), expected)
    except Exception:
        print("結果: 不合格")
        raise
    print("出力比較: 許容誤差内")
    print("結果: 合格")

    # 異常系テスト1〜2: muのNoneと代表的な不適切型1種を確認する。
    # 異常系テスト3〜7: muの正数・有限値条件だけを1ケースずつ不正にする。
    invalidCases = [
        ("muがNone", None, TypeError, "muにNoneは指定できません"),
        ("muがstr", "1", TypeError, "muはfloat型である必要があります"),
    ]
    for name, mu in [("muが0", 0.0), ("muが負", -1.0), ("muがNaN", float("nan")),
                     ("muが正の無限大", float("inf")), ("muが負の無限大", -float("inf"))]:
        invalidCases.append((name, mu, ValueError, "muは0より大きい有限値である必要があります"))
    for name, mu, exception, message in invalidCases:
        expected = f"{exception.__name__}: {message}"
        start("異常系テスト", "_makeGaussianWeight", name,
              {"mu": mu}, expected,
              f"_makeGaussianWeight({mu!r})")
        print("期待条件: 例外型と日本語メッセージの完全一致")
        try:
            _makeGaussianWeight(mu)
        except Exception as error:
            actual = f"{type(error).__name__}: {error}"
            print(f"実際の出力: {actual!r}")
            if type(error) is not exception or actual != expected:
                print("出力比較: 不一致\n結果: 不合格")
                raise AssertionError("期待する例外と異なります") from error
        else:
            print("実際の出力: 例外なし\n結果: 不合格")
            raise AssertionError("期待する例外が発生しませんでした")
        print("出力比較: 一致\n結果: 合格")

    print("\n_makeGaussianWeight 集計")
    for category, count in counts.items():
        print(f"{category}: {count}/{count}件合格")
    total = sum(counts.values())
    print(f"全テスト合格: {total}/{total}")
