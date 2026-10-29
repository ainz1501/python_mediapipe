import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.modules.depthFromDefocus import FocalStack, calcDataCost, calcPixelGradientStrength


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

    def runKnownCase(name, normalizedImage, expectedX, expectedY, expectedChannel, expectedS):
        startCase(
            "個別テスト", "calcPixelGradientStrength", name,
            "正規化済み画像を直接入力し、5つの戻り値と各中間値の既知出力を検証します。",
            "outputs = calcPixelGradientStrength(normalizedImage)",
        )
        display("入力 normalizedImage", normalizedImage)
        print("期待条件: tupleの5要素、浮動小数点配列、有限値、指定shape、入力変更なし")
        print("期待条件: 中間値はrtol=0.0、atol=1e-4。指数変換値は0より大きく1以下")
        original = normalizedImage.copy()
        expectedShapes = [expectedS.shape, expectedS.shape,
                          expectedChannel.shape, expectedX.shape, expectedY.shape]
        display("期待出力 shape順序", expectedShapes)
        # 期待値は既知定数から作成し、対象の戻り値は加工せずに比較する。
        try:
            outputs = calcPixelGradientStrength(normalizedImage)
            assert isinstance(outputs, tuple) and len(outputs) == 5
            for index, output in enumerate(outputs):
                assert isinstance(output, np.ndarray)
                assert output.shape == expectedShapes[index]
                assert np.issubdtype(output.dtype, np.floating)
                assert np.all(np.isfinite(output))
            transformed, S, channelStrength, gradientX, gradientY = outputs
            display("実際の出力 shape順序", [value.shape for value in outputs])
            display("実際の出力 pixelGradientStrength", transformed)
            assert np.all((transformed > 0.0) & (transformed <= 1.0))
            assert np.all(S >= 0.0) and np.all(channelStrength >= 0.0)
            print("指数変換値の型・shape・有限性・値域: 合格（数値そのものは比較しません）")
            for label, actual, expected in [
                ("S", S, expectedS),
                ("channelGradientStrength", channelStrength, expectedChannel),
                ("gradientX", gradientX, expectedX),
                ("gradientY", gradientY, expectedY),
            ]:
                display(f"期待出力 {label}", expected)
                display(f"実際の出力 {label}", actual)
                # 誤差は表示と判定のためだけに計算し、出力配列自体は変更しない。
                difference = np.abs(actual - expected)
                display(f"絶対誤差 {label}", difference)
                print(f"最大絶対誤差: {float(np.max(difference)):.17g}、許容誤差: {ATOL}")
                np.testing.assert_allclose(actual, expected, rtol=0.0, atol=ATOL)
                print(f"{label}の比較: 許容誤差内、合格")
            np.testing.assert_array_equal(normalizedImage, original)
        except Exception as error:
            print(f"例外: {type(error).__name__}: {error}")
            print("結果: 不合格")
            raise
        print("出力比較: 許容誤差内")
        print("結果: 合格")

    # 個別テスト1: ゼロ画像のS、水平・垂直勾配、チャネル別強度はすべて0。
    zeroChannels = np.zeros((3, 2, 3))
    runKnownCase("ゼロ画像", zeroChannels, zeroChannels, zeroChannels,
                 zeroChannels, np.zeros((2, 3)))

    # 個別テスト2: 1画素画像では中心係数0、周囲は画像範囲外なので勾配は0。
    singlePixel = np.array([[[0.8]]])
    runKnownCase("1画素と画像範囲外", singlePixel, np.zeros((1, 1, 1)),
                 np.zeros((1, 1, 1)), np.zeros((1, 1, 1)), np.zeros((1, 1)))

    # 個別テスト3: 高さ1・幅2で左右の勾配符号と未正規化Sobel係数2を確認する。
    rectangle = np.array([[[0.25, 0.5]]])
    runKnownCase("長方形画像の勾配符号", rectangle, np.array([[[1.0, -0.5]]]),
                 np.zeros((1, 1, 2)), np.array([[[1.0, 0.5]]]), np.array([[1.0, 0.5]]))

    # 個別テスト4: float32入力の2チャネルを統合し、チャネル方向L2ノルムを確認する。
    twoChannels = np.array([[[0.25, 0.5]], [[0.25, 0.5]]], dtype=np.float32)
    runKnownCase(
        "単精度入力と複数チャネルの統合", twoChannels,
        np.array([[[1.0, -0.5]], [[1.0, -0.5]]]), np.zeros((2, 1, 2)),
        np.array([[[1.0, 0.5]], [[1.0, 0.5]]]), np.sqrt(np.array([[2.0, 0.5]])),
    )

    # 個別テスト5: 確認済みの3×3×3画像を先に正規化して、全中間値を比較する。
    image = np.array([
        [[22, 198, 167], [112, 110, 219], [22, 178, 51]],
        [[24, 134, 249], [188, 194, 183], [201, 131, 32]],
        [[214, 115, 128], [94, 46, 237], [200, 164, 103]],
    ])
    normalizedImage = image.astype(float) / 255.0
    # 以下は独立に確認した整数分子。テスト対象を使って期待値を生成しない。
    expectedXNumerator = np.array([
        [[506, 397, -506], [596, 388, -596], [466, 165, -466]],
        [[462, 445, -462], [653, 46, -653], [456, -343, -456]],
        [[276, -29, -276], [371, 103, -371], [374, -51, -374]],
    ])
    expectedYNumerator = np.array([
        [[334, 551, 548], [-20, -156, -252], [-334, -551, -548]],
        [[570, 759, 560], [351, -46, -437], [-570, -759, -560]],
        [[234, 423, 520], [21, 59, -1], [-234, -423, -520]],
    ])
    expectedChannel = np.sqrt(expectedXNumerator**2 + expectedYNumerator**2) / 255.0
    expectedS = np.sqrt(np.array([
        [1036868, 1415086, 1429960],
        [1043308, 193202, 1173740],
        [1056180, 1206086, 1449272],
    ], dtype=float)) / 255.0
    runKnownCase("既知の3チャネル3行3列画像", normalizedImage,
                 expectedXNumerator / 255.0, expectedYNumerator / 255.0,
                 expectedChannel, expectedS)

    # 統合テスト1: 呼び出し元が正規化と5要素の受け取りを行い、Gaussian集約関数へ渡す。
    startCase("統合テスト", "calcDataCost", "呼び出し元との接続",
              "実際のFocalStackから勾配関数を通し、Gaussian集約の既知出力を確認します。",
              "actualCost = calcDataCost(stack)")
    stack = FocalStack(image[np.newaxis].astype(float), 0.05, np.array([1.0]), 0.01, 0.000005)
    for key, value in vars(stack).items():
        display(f"入力 focalStack.{key}", value)
    expectedCost = np.array([[[0.00029317775996069956,0.0002939122996448838,0.0002929133656494455],[0.000294063765968277,0.0002948005491668095,0.0002937986194362757],[0.0002932150654598726,0.00029394974323687043,0.0002929507257008598]]])
    print("期待条件: (K,H,W)の有限な浮動小数点配列で既知出力と一致")
    display("期待出力", expectedCost)
    try:
        actualCost = calcDataCost(stack)
        display("実際の出力", actualCost)
        np.testing.assert_allclose(actualCost, expectedCost, rtol=0.0, atol=1e-4)
        assert actualCost.shape == (1, 3, 3)
        assert np.issubdtype(actualCost.dtype, np.floating)
        assert np.all(np.isfinite(actualCost))
    except Exception as error:
        print(f"例外: {type(error).__name__}: {error}")
        print("結果: 不合格")
        raise
    print("出力比較: 一致")
    print("結果: 合格")

    # 異常系テスト1〜4: None、不正型、整数要素、不正次元をそれぞれ確認する。
    invalidCases = [
        ("None入力", None, "TypeError: normalizedImageにNoneは指定できません"),
        ("不適切なstr型", "image", "TypeError: normalizedImageはnp.ndarray型である必要があります"),
        ("整数型要素", np.zeros((1, 2, 2), dtype=int),
         "TypeError: normalizedImageの要素は浮動小数点型である必要があります"),
        ("不正な次元", np.zeros((2, 2)),
         "ValueError: normalizedImageは(C, H, W)の形状である必要があります"),
    ]
    # 異常系テスト5〜7: C、H、Wの各次元が0の場合を個別に確認する。
    for axis, label in enumerate(("C", "H", "W")):
        shape = [1, 2, 2]
        shape[axis] = 0
        invalidCases.append((f"{label}が0", np.empty(tuple(shape)),
                             "ValueError: チャネル数、高さ、幅はすべて1以上である必要があります"))
    # 異常系テスト8〜12: 他の入力条件を維持して値域・有限性だけを不正にする。
    for label, value in [("負の画素値", -0.1), ("1を超える画素値", 1.1),
                         ("NaN", np.nan), ("正の無限大", np.inf), ("負の無限大", -np.inf)]:
        invalidCases.append((label, np.array([[[value]]]),
                             "ValueError: normalizedImageの画素値は0以上1以下の有限値である必要があります"))
    for name, argument, expected in invalidCases:
        startCase("異常系テスト", "calcPixelGradientStrength", name,
                  "不正入力を直接渡し、例外型と日本語メッセージを比較します。",
                  "calcPixelGradientStrength(argument)")
        display("入力", argument)
        print(f"期待条件: {expected}")
        display("期待出力", expected)
        try:
            calcPixelGradientStrength(argument)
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

    print("\ncalcPixelGradientStrength 集計")
    for category, count in counts.items():
        print(f"{category}: {count}/{count}件合格")
    total = sum(counts.values())
    print(f"全テスト合格: {total}/{total}")
