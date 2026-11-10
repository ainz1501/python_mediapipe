import sys
from pathlib import Path
from pprint import pformat

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.modules.depthFromDefocus import FocalStack, calcBlurPixel, makeGaussianBlurKernel, makeGaussianFullKernel


def makeStack(shape=(2, 2, 1, 2), focuses=(2., 3.)):
    # 入力準備だけを行い、実際のFocalStackクラスを使用する。
    return FocalStack(np.arange(np.prod(shape), dtype=float).reshape(shape),
                      1.0, np.array(focuses, dtype=float), 2.0, 0.25)


def describe(value):
    # 入出力を変更せず、全属性・全要素を日本語のテスト表示へ渡す。
    if isinstance(value, FocalStack):
        return {key: describe(item) for key, item in vars(value).items()}
    if isinstance(value, np.ndarray):
        return {"shape": value.shape, "要素型": str(value.dtype), "値": value.tolist()}
    return value


if __name__ == "__main__":
    counts = {"個別テスト": 0, "統合テスト": 0, "異常系テスト": 0}

    def run(category, name, inputs, expected):
        counts[category] += 1
        print(f"\n[{category} {counts[category]}] {name}")
        print(f"対象関数: makeGaussianFullKernel\n概要: {name}")
        before = pformat({key: describe(value) for key, value in inputs.items()})
        print(f"入力: {before}\n実行コード: makeGaussianFullKernel(**inputs)")
        print("期待条件: 型・shape・全値・入力保持。数値はrtol=0.0、atol=1e-4、例外は型と日本語メッセージが一致")
        print(f"期待出力: {describe(expected)}")
        try:
            try:
                actual = makeGaussianFullKernel(**inputs)
            except (TypeError, ValueError) as error:
                actual = f"{type(error).__name__}: {error}"
            print(f"実際の出力: {describe(actual)}")
            if isinstance(expected, str):
                assert actual == expected
            else:
                assert isinstance(actual, np.ndarray)
                assert actual.shape == expected.shape
                assert np.issubdtype(actual.dtype, np.floating)
                assert np.all(np.isfinite(actual)) and np.all(actual >= 0.0)
                np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-4)
            assert before == pformat({key: describe(value) for key, value in inputs.items()})
        except Exception:
            print("出力比較: 不一致\n結果: 不合格")
            raise
        print("出力比較: 一致\n結果: 合格")
        return actual

    # 個別テスト1: sigma=2の重みと、合焦・閾値未満の重みを画像順に配置する。
    # 定数はDecimal精度60桁で、17点のGaussian和の二乗から独立に算出した。
    center = 0.0397901351407640180489375107953324402473
    adjacent = 0.0351146710151467099239228806481952723506
    diagonal = 0.0309885884061440418319224399089744302237
    base = {"depthMap": np.array([[4., 2.]], dtype=float), "focalStack": makeStack()}
    run("個別テスト", "非正方形・複数画像・画素別深度・既定カーネル", base,
        np.array([[center, adjacent], [0., 1.], [1., 0.], [0., 1.]], dtype=float))

    # 個別テスト2: 高さと幅を取り違えず、縦方向の2画素も同じ重みになる。
    run("個別テスト", "縦長画像の行優先配置",
        {"depthMap": np.array([[4.], [2.]], dtype=float), "focalStack": makeStack((2, 2, 2, 1))},
        np.array([[center, adjacent], [0., 1.], [1., 0.], [0., 1.]], dtype=float))

    # 個別テスト3: 2×2画像の全行を固定期待行列と比較し、境界の再正規化がないことを確認する。
    squareStack = makeStack((1, 2, 2, 2), (2.,))
    squareDepth = np.full((2, 2), 4., dtype=float)
    squareExpected = np.array([
        [center, adjacent, adjacent, diagonal],
        [adjacent, center, diagonal, adjacent],
        [adjacent, diagonal, center, adjacent],
        [diagonal, adjacent, adjacent, center],
    ], dtype=float)
    run("個別テスト", "2次元配置・画像外0・境界の再正規化なし",
        {"depthMap": squareDepth, "focalStack": squareStack}, squareExpected)

    # 個別テスト4: 合焦時は対応する入力画素の列だけ1で、他の列は0になる。
    run("個別テスト", "合焦時の単位行列",
        {"depthMap": np.full((2, 2), 2., dtype=float), "focalStack": squareStack}, np.eye(4, dtype=float))

    # 個別テスト5: 1画素でも局所カーネル全体で正規化された中心値をそのまま配置する。
    run("個別テスト", "1画素の非ゼロGaussian",
        {"depthMap": np.array([[4.]], dtype=float), "focalStack": makeStack((1, 1, 1, 1), (2.,))},
        np.array([[center]], dtype=float))

    # 個別テスト6: 画像値とチャネル数に依存せず、同じ光学条件で同じ行列を返す。
    channels = makeStack((1, 3, 2, 2), (2.,))
    channels.img[:] = 255.
    run("個別テスト", "複数チャネル共通の行列と画像値上限",
        {"depthMap": squareDepth, "focalStack": channels}, squareExpected)

    # 個別テスト7: 指定した3×3局所カーネルの既知値を、全出力画素へ配置する。
    smallCenter = 0.1308011838638283
    smallAdjacent = 0.11543163961422663
    smallDiagonal = 0.10186806441981629
    smallExpected = np.array([
        [smallCenter, smallAdjacent, smallAdjacent, smallDiagonal],
        [smallAdjacent, smallCenter, smallDiagonal, smallAdjacent],
        [smallAdjacent, smallDiagonal, smallCenter, smallAdjacent],
        [smallDiagonal, smallAdjacent, smallAdjacent, smallCenter],
    ], dtype=float)
    run("個別テスト", "局所サイズ3の明示指定",
        {"depthMap": squareDepth, "focalStack": squareStack, "maxKernelSize": 3}, smallExpected)
    # 個別テスト8: 最小サイズ1では中心だけのカーネルを使い、単位行列になる。
    run("個別テスト", "局所サイズ1の境界値",
        {"depthMap": squareDepth, "focalStack": squareStack, "maxKernelSize": 1}, np.eye(4, dtype=float))
    # 個別テスト9: 17の明示指定と従来の省略時が同じ既知行列になる。
    run("個別テスト", "既定サイズ17の明示指定",
        {"depthMap": squareDepth, "focalStack": squareStack, "maxKernelSize": 17}, squareExpected)

    # 統合テスト1: 同じ行列を2チャネルに適用し、独立に手計算したボケ画素値と比較する。
    matrix = run("統合テスト", "行列生成とチャネル別ボケ生成の接続",
                 {"depthMap": base["depthMap"], "focalStack": base["focalStack"]},
                 np.array([[center, adjacent], [0., 1.], [1., 0.], [0., 1.]], dtype=float))
    image = np.array([[[1., 2.]], [[3., 4.]]], dtype=float)
    expectedBlur = np.array([[0.11001947717105744, 2., 1., 2.],
                             [0.2598290894828789, 4., 3., 4.]], dtype=float)
    actualBlur = np.stack([matrix @ channel.reshape(-1) for channel in image])
    print(f"入力AIFImage: {image}\n実行コード: matrix @ channel.reshape(-1)")
    print(f"期待出力: {expectedBlur}\n実際の出力: {actualBlur}")
    np.testing.assert_allclose(actualBlur, expectedBlur, rtol=0.0, atol=1e-4)

    # 統合テスト2: 実際の局所積和と行列積が全チャネル・全画素で一致することを確認する。
    # これは固定期待値テストに追加する相互整合性確認であり、既知値の代用ではない。
    matrix = run("統合テスト", "calcBlurPixelの実積和との整合性",
                 {"depthMap": squareDepth, "focalStack": squareStack}, squareExpected)
    image = squareStack.img[0].copy()
    actualBlur = np.stack([matrix @ channel.reshape(-1) for channel in image])
    localBlur = np.empty_like(image)
    for y in range(2):
        for x in range(2):
            kernel = makeGaussianBlurKernel(squareDepth[y, x], squareStack.focalLength,
                                            squareStack.focusDistance[0], squareStack.apertureDiameter,
                                            squareStack.pixelSize)
            localBlur[:, y, x] = calcBlurPixel(image, kernel, x, y)
    print(f"実行コード: calcBlurPixel(image, kernel, x, y)\n入力AIFImage: {image}")
    print(f"期待出力（実局所積和）: {localBlur.reshape(2, 4)}\n実際の出力（行列積）: {actualBlur}")
    np.testing.assert_allclose(actualBlur, localBlur.reshape(2, 4), rtol=0.0, atol=1e-4)

    # 異常系テスト1〜4: 両引数のNoneと不適切な型を独立に確認する。
    for key in base:
        for value in (None, "不正"):
            message = (f"{key}にNoneは指定できません" if value is None else
                       "depthMapはnp.ndarray型である必要があります" if key == "depthMap" else
                       "focalStackはFocalStack型である必要があります")
            run("異常系テスト", key + "の" + repr(value), dict(base, **{key: value}), "TypeError: " + message)

    # 異常系テスト: 省略可能でもNone・型違反・boolは拒否し、正の奇数だけ許可する。
    for value in (None, "不正", True, 0, -1, 2):
        expected = ("TypeError: maxKernelSizeはint型である必要があります" if type(value) is not int
                    else "ValueError: maxKernelSizeは1以上の奇数である必要があります")
        run("異常系テスト", "maxKernelSizeの" + repr(value), dict(base, maxKernelSize=value), expected)

    # 異常系テスト: 深度の型、次元、空軸、画像との対応、数値条件を1項目ずつ確認する。
    cases = [("整数要素", np.ones((1, 2), dtype=int), "TypeError: depthMapの要素は浮動小数点型である必要があります"),
             ("次元", np.ones(2, dtype=float), "ValueError: depthMapは(H, W)の形状である必要があります")]
    for shape in ((0, 2), (1, 0)):
        cases.append(("空軸" + str(shape), np.empty(shape, dtype=float), "ValueError: depthMapの各軸は1以上である必要があります"))
    for shape in ((2, 2), (1, 1)):
        cases.append(("画像サイズ不一致" + str(shape), np.ones(shape, dtype=float),
                      "ValueError: depthMapのshapeはfocalStack.imgの(H, W)と一致する必要があります"))
    for value in (0., -1., np.nan, np.inf, -np.inf):
        depth = base["depthMap"].copy()
        depth[0, 0] = value
        message = "要素は有限値である必要があります" if not np.isfinite(value) else "要素は0より大きい必要があります"
        cases.append((repr(value), depth, "ValueError: depthMapの" + message))
    for name, value, expected in cases:
        run("異常系テスト", "depthMapの" + name, dict(base, depthMap=value), expected)

    # 異常系テスト: 構築後に属性を変えた実インスタンスも再検証する。
    # 不正入力の準備であり、関数の実行中には入力や戻り値を変更しない。
    attributeCases = [
        ("img", "不正", "TypeError: focalStack.imgはnp.ndarray型である必要があります"),
        ("img", np.ones((2, 2, 1, 2), dtype=int), "TypeError: focalStack.imgの要素は浮動小数点型である必要があります"),
        ("img", np.ones((2, 1, 2), dtype=float), "ValueError: focalStack.imgは(K, C, H, W)の形状である必要があります"),
    ]
    for axis in range(4):
        shape = list(base["focalStack"].img.shape)
        shape[axis] = 0
        attributeCases.append(("img", np.empty(shape, dtype=float), "ValueError: focalStack.imgの各軸は1以上である必要があります"))
    for value in (np.nan, np.inf, -np.inf, -1., 256.):
        image = base["focalStack"].img.copy()
        image.flat[0] = value
        message = "要素は有限値である必要があります" if not np.isfinite(value) else "値は0以上255以下である必要があります"
        attributeCases.append(("img", image, "ValueError: focalStack.imgの" + message))
    for key in ("focalLength", "apertureDiameter", "pixelSize"):
        for value in (None, "不正", 0., -1., np.nan, np.inf, -np.inf):
            message = ("TypeError: " + f"focalStack.{key}は浮動小数点スカラーである必要があります"
                       if not isinstance(value, float) else "ValueError: " + f"focalStack.{key}は" +
                       ("有限値である必要があります" if not np.isfinite(value) else "0より大きい必要があります"))
            attributeCases.append((key, value, message))
    attributeCases += [
        ("focusDistance", None, "TypeError: focalStack.focusDistanceはnp.ndarray型である必要があります"),
        ("focusDistance", "不正", "TypeError: focalStack.focusDistanceはnp.ndarray型である必要があります"),
        ("focusDistance", np.array([2, 3]), "TypeError: focalStack.focusDistanceの要素は浮動小数点型である必要があります"),
    ]
    for shape in ((2, 1), (1,), (0,)):
        attributeCases.append(("focusDistance", np.ones(shape, dtype=float),
                               "ValueError: focalStack.focusDistanceは画像枚数Kに一致する(K,)の形状である必要があります"))
    for value in (0., -1., np.nan, np.inf, -np.inf, 1., 0.5):
        message = ("要素は有限値である必要があります" if not np.isfinite(value) else
                   "要素は0より大きい必要があります" if value <= 0 else
                   "要素はfocalLengthより大きい必要があります")
        attributeCases.append(("focusDistance", np.array([2., value], dtype=float), "ValueError: focalStack.focusDistanceの" + message))
    for index, (key, value, expected) in enumerate(attributeCases, 1):
        stack = makeStack()
        setattr(stack, key, value)
        run("異常系テスト", f"撮影属性の条件違反{index}: {key}",
            dict(base, focalStack=stack), expected)

    for category, count in counts.items():
        print(f"{category}: {count}/{count}件合格")
    print(f"全体: {sum(counts.values())}/{sum(counts.values())}件合格")
