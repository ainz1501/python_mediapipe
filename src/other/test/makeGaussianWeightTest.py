import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.modules.depthFromDefocus import makeGaussianWeight, calcGaussianWeightedSharpness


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
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=ATOL)

    # 個別テスト1: mu=1の3×3重みを、独立した高精度計算の既知値と比較する。
    # 個別テスト2: 半径0では中心1要素だけとなることを確認する。
    # 個別テスト3: 指数計算結果の0を許容することを確認する。
    # 個別テスト4: muの二乗が0へ丸まる極小値でも正しく計算できるか確認する。
    # 個別テスト5: 大きな有限muでは重みが均一へ近づくことを確認する。
    delta = np.array([[0., 0., 0.], [0., 1., 0.], [0., 0., 0.]])
    normalCases = [
        ("3×3の既知重み", 1.0, 1, np.array([
            [0.0751136079541115, 0.12384140315297397, 0.0751136079541115],
            [0.12384140315297397, 0.2041799555716581, 0.12384140315297397],
            [0.0751136079541115, 0.12384140315297397, 0.0751136079541115],
        ])),
        ("半径0", 1.0, 0, np.array([[1.0]])),
        ("指数計算のアンダーフロー", 0.01, 1, delta),
        ("極小の有限mu", 1e-200, 1, delta),
        ("大きな有限mu", 1e308, 1, np.full((3, 3), 1.0 / 9.0)),
    ]
    for name, mu, radius, expected in normalCases:
        start("個別テスト", "makeGaussianWeight", name,
              {"mu": mu, "patchRadius": radius}, expected,
              f"actual = makeGaussianWeight({mu!r}, {radius})")
        print(f"期待条件: 浮動小数点配列、有限かつ非負、総和1、対称、中心最大、rtol=0、atol={ATOL}")
        try:
            actual = makeGaussianWeight(mu, radius)
            compare(actual, expected)
            # 総和、上下左右の対称性、等距離点、中心最大を数値で検証する。
            np.testing.assert_allclose(actual.sum(), 1.0, rtol=0.0, atol=ATOL)
            np.testing.assert_allclose(actual, actual[::-1, :], rtol=0.0, atol=ATOL)
            np.testing.assert_allclose(actual, actual[:, ::-1], rtol=0.0, atol=ATOL)
            np.testing.assert_allclose(actual, actual.T, rtol=0.0, atol=ATOL)
            assert actual[radius, radius] == actual.max()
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

    # 異常系テスト1〜4: 各引数のNoneと代表的な不適切型1種を確認する。
    # 異常系テスト5〜9: muの正数・有限値条件だけを1ケースずつ不正にする。
    # 異常系テスト10: 負の半径を直接入力する。
    invalidCases = [
        ("muがNone", None, 1, TypeError, "muにNoneは指定できません"),
        ("半径がNone", 1.0, None, TypeError, "patchRadiusにNoneは指定できません"),
        ("muがstr", "1", 1, TypeError, "muはfloat型である必要があります"),
        ("半径がstr", 1.0, "1", TypeError, "patchRadiusはint型である必要があります"),
    ]
    for name, mu in [("muが0", 0.0), ("muが負", -1.0), ("muがNaN", float("nan")),
                     ("muが正の無限大", float("inf")), ("muが負の無限大", -float("inf"))]:
        invalidCases.append((name, mu, 1, ValueError, "muは0より大きい有限値である必要があります"))
    invalidCases.append(("半径が負", 1.0, -1, ValueError, "patchRadiusは0以上である必要があります"))
    for name, mu, radius, exception, message in invalidCases:
        expected = f"{exception.__name__}: {message}"
        start("異常系テスト", "makeGaussianWeight", name,
              {"mu": mu, "patchRadius": radius}, expected,
              f"makeGaussianWeight({mu!r}, {radius!r})")
        print("期待条件: 例外型と日本語メッセージの完全一致")
        try:
            makeGaussianWeight(mu, radius)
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

    print("\nmakeGaussianWeight 集計")
    for category, count in counts.items():
        print(f"{category}: {count}/{count}件合格")
    total = sum(counts.values())
    print(f"全テスト合格: {total}/{total}")
