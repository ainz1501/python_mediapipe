import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.modules.depthFromDefocus import (
    FocalStack, calcDataCost, calcGaussianWeightedSharpness, _makeGaussianWeight,
)


if __name__ == "__main__":
    counts = {"個別テスト": 0, "統合テスト": 0, "異常系テスト": 0}
    ATOL = 1e-4

    def display(name, value):
        # 比較用配列を変更せず、末尾まで最大17桁で全要素を表示する。
        if isinstance(value, np.ndarray):
            print(f"{name}: 型=ndarray、shape={value.shape}、要素型={value.dtype}")
            print(np.array2string(
                value, threshold=sys.maxsize,
                formatter={"float_kind": lambda number: format(float(number), ".17g")},
            ))
        else:
            print(f"{name}: {value!r}")

    def startCase(category, target, name, overview, code):
        counts[category] += 1
        print(f"\n[{category} {counts[category]}] {name}")
        print(f"対象関数 : {target}")
        print(f"概要     : {overview}")
        print(f"実行コード: {code}")

    def compareResult(actual, expected):
        # 戻り値を加工せず、型・shape・値域と既知出力を比較する。
        assert isinstance(actual, np.ndarray)
        assert actual.shape == expected.shape
        assert np.issubdtype(actual.dtype, np.floating)
        assert np.all(np.isfinite(actual)) and np.all(actual >= 0.0)
        if np.any(expected > 0.0):
            assert np.all(actual > 0.0)
        display("実際の出力", actual)
        difference = np.abs(actual - expected)
        display("絶対誤差", difference)
        print(f"最大絶対誤差: {float(np.max(difference)):.17g}、許容誤差: {ATOL}")
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=ATOL)

    # 個別テスト1: _makeGaussianWeight()へmuのみを直接渡す。
    startCase("個別テスト", "_makeGaussianWeight", "正規化Gaussian重み",
              "3×3の正規化重みを、独立した高精度計算の既知出力と比較します。",
              "actual = _makeGaussianWeight(0.5)")
    display("入力", {"mu": 0.5})
    print("期待条件: 有限な浮動小数点配列、shape=(3,3)、既知の正規化重み")
    expected = np.array([
        [0.011343736558495073, 0.0838195058022106, 0.011343736558495073],
        [0.0838195058022106, 0.6193470305571773, 0.0838195058022106],
        [0.011343736558495073, 0.0838195058022106, 0.011343736558495073],
    ])
    display("期待出力", expected)
    try:
        compareResult(_makeGaussianWeight(0.5), expected)
    except Exception as error:
        print(f"例外: {type(error).__name__}: {error}")
        print("結果: 不合格")
        raise
    print("出力比較: 許容誤差内")
    print("結果: 合格")

    # 個別テスト2: ゼロ入力と、53×53パッチが画像外を参照するケースを確認する。
    # 個別テスト3: 1画素の境界値1を入力して確認する。
    # 個別テスト4: float32の非正方形入力で境界値0と1を含めて確認する。
    normalCases = [
        ("ゼロ入力", np.zeros((2, 2)), np.zeros((2, 2))),
        ("1画素・上限値1", np.array([[1.0]]), np.array([[0.0010249605261629328]])),
        ("長方形・単精度・0と1", np.array([[0.0, 0.5, 1.0], [0.25, 0.75, 0.125]],
                                       dtype=np.float32), np.array([[0.0026697756740803953,0.0026829548701877955,0.002680331068716032],[0.002668669127642546,0.0026818249811113386,0.0026791844469849714]])),
    ]
    for name, values, expected in normalCases:
        startCase("個別テスト", "calcGaussianWeightedSharpness", name,
                  "実際のGaussian重みと集約を通した既知出力を確認します。",
                  "actual = calcGaussianWeightedSharpness(values)")
        display("入力", values)
        print("期待条件: 入力と同じshape、浮動小数点、有限かつ非負、入力変更なし")
        display("期待出力", expected)
        original = values.copy()
        try:
            actual = calcGaussianWeightedSharpness(values)
            compareResult(actual, expected)
            np.testing.assert_array_equal(values, original)
        except Exception as error:
            print(f"例外: {type(error).__name__}: {error}")
            print("結果: 不合格")
            raise
        print("出力比較: 許容誤差内")
        print("結果: 合格")

    # 統合テスト1: 呼び出し元から実際の勾配計算と重み付き集約を順に実行する。
    startCase("統合テスト", "calcDataCost", "焦点スタックからの接続",
              "勾配と集約の本体を実行し、正規化重みによる既知コストを確認します。",
              "actual = calcDataCost(stack)")
    stack = FocalStack(np.array([[[[0.0, 255.0], [51.0, 204.0]]]]),
                       0.05, np.array([1.0]), 0.01, 0.000005)
    for key, value in vars(stack).items():
        display(f"入力 focalStack.{key}", value)
    expected = np.array([[[0.0004113642012207173,0.00041192175007212744],[0.00041130622709030984,0.0004118633505850186]]])
    print("期待条件: shape=(1,2,2)、浮動小数点配列、有限かつ非負、既知出力と一致")
    display("期待出力", expected)
    try:
        compareResult(calcDataCost(stack), expected)
    except Exception as error:
        print(f"例外: {type(error).__name__}: {error}")
        print("結果: 不合格")
        raise
    print("出力比較: 許容誤差内")
    print("結果: 合格")

    # 異常系テスト1〜4: None、不正型、整数要素、不正次元を直接入力する。
    invalidCases = [
        ("None", None, "TypeError: pixelGradientStrengthにNoneは指定できません"),
        ("不適切なstr型", "values", "TypeError: pixelGradientStrengthはnp.ndarray型である必要があります"),
        ("整数要素", np.zeros((2, 2), dtype=int),
         "TypeError: pixelGradientStrengthの要素は浮動小数点型である必要があります"),
        ("不正次元", np.zeros((1, 2, 2)),
         "ValueError: pixelGradientStrengthは(H, W)の形状である必要があります"),
    ]
    # 異常系テスト5〜6: 高さ0と幅0を個別に確認する。
    for name, shape in [("高さ0", (0, 2)), ("幅0", (2, 0))]:
        invalidCases.append((name, np.empty(shape), "ValueError: 高さと幅はともに1以上である必要があります"))
    # 異常系テスト7〜11: 値域または有限性だけを不正にする。
    for name, value in [("負の値", -0.1), ("1を超える値", 1.1), ("NaN", np.nan),
                        ("正の無限大", np.inf), ("負の無限大", -np.inf)]:
        invalidCases.append((name, np.array([[value]]),
                             "ValueError: pixelGradientStrengthの値は0以上1以下の有限値である必要があります"))
    for name, values, expected in invalidCases:
        startCase("異常系テスト", "calcGaussianWeightedSharpness", name,
                  "実関数へ不正入力を渡し、例外型と日本語メッセージを比較します。",
                  "calcGaussianWeightedSharpness(values)")
        display("入力", values)
        print(f"期待条件: {expected}")
        display("期待出力", expected)
        try:
            calcGaussianWeightedSharpness(values)
        except (TypeError, ValueError) as error:
            actual = f"{type(error).__name__}: {error}"
            display("実際の出力", actual)
            if actual != expected:
                print("出力比較: 不一致")
                print("結果: 不合格")
                raise AssertionError("例外が期待値と異なります") from error
        else:
            print("実際の出力: 例外なし")
            print("結果: 不合格")
            raise AssertionError("期待した例外が発生しませんでした")
        print("出力比較: 一致")
        print("結果: 合格")

    print("\ncalcGaussianWeightedSharpness 集計")
    for category, count in counts.items():
        print(f"{category}: {count}/{count}件合格")
    total = sum(counts.values())
    print(f"全テスト合格: {total}/{total}")
