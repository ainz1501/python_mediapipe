import sys
from pathlib import Path
from pprint import pformat

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.modules.depthFromDefocus import FocalStack, gridSearch, makeGaussianBlurKernel


if __name__ == "__main__":
    counts = {"個別テスト": 0, "統合テスト": 0, "異常系テスト": 0}

    def describe(value):
        # 要素を丸めずに表示し、float64など特定の精度の一致は要求しない。
        if isinstance(value, np.ndarray):
            return {"型": "ndarray", "shape": value.shape, "値": value.tolist()}
        if isinstance(value, FocalStack):
            return {key: describe(item) for key, item in vars(value).items()}
        return value

    def run(category, name, function, inputs, expected, shapeOnly=False):
        counts[category] += 1
        print(f"\n[{category} {counts[category]}] {name}")
        print(f"対象関数: {function.__name__}")
        print(f"概要: {name}。実関数の出力を独立に用意した期待値と比較する")
        before = pformat({key: describe(value) for key, value in inputs.items()}, sort_dicts=False)
        print(f"入力: {before}")
        print(f"実行コード: {function.__name__}(**inputs)")
        print("期待条件: 浮動小数点配列・shape・全値、非負・有限・総和1・対称性。rtol=0、atol=1e-4")
        print(f"期待出力: {pformat(describe(expected), sort_dicts=False)}")
        try:
            try:
                # 入力を直接渡し、対象関数や呼び出し先を差し替えない。
                actual = function(**inputs)
            except (TypeError, ValueError) as error:
                if not isinstance(expected, str):
                    raise
                actual = f"{type(error).__name__}: {error}"
            shown = describe(actual)
            print(f"実際の出力: {pformat(shown, sort_dicts=False)}")
            if isinstance(actual, np.ndarray):
                print(f"実際の要素型: {actual.dtype}（条件は浮動小数点型）")
                assert np.issubdtype(actual.dtype, np.floating)
                assert np.all(np.isfinite(actual)) and np.all(actual >= 0.0)
                np.testing.assert_allclose(actual.sum(), 1.0, rtol=0.0, atol=1e-4)
                np.testing.assert_allclose(actual, actual[::-1, :], rtol=0.0, atol=1e-4)
                np.testing.assert_allclose(actual, actual[:, ::-1], rtol=0.0, atol=1e-4)
                r = actual.shape[0] // 2
                assert actual[r, r] == np.max(actual)
                if shapeOnly:
                    # 17×17は全要素の手計算を行わず、shapeと不変条件だけを比較する。
                    shown = {"型": "ndarray", "shape": actual.shape, "浮動小数点": True,
                             "有限かつ非負": True, "総和": float(actual.sum())}
                    assert shown == expected
                else:
                    assert actual.shape == expected.shape
                    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-4)
            elif function is gridSearch and isinstance(actual, tuple):
                # 現在の3戻り値と、独立計算した候補順のMSE配列まで比較する。
                assert len(actual) == 3 and all(type(value) is float for value in actual[:2])
                np.testing.assert_allclose(actual[:2], expected[:2], rtol=0.0, atol=1e-4)
                assert isinstance(actual[2], np.ndarray) and actual[2].shape == (3,)
                assert np.issubdtype(actual[2].dtype, np.floating)
                np.testing.assert_allclose(actual[2], expected[2], rtol=0.0, atol=1e-4)
            else:
                assert actual == expected
            after = pformat({key: describe(value) for key, value in inputs.items()}, sort_dicts=False)
            assert before == after
        except Exception as error:
            print(f"確認エラー: {type(error).__name__}: {error}")
            print("出力比較: 不一致\n結果: 不合格")
            raise
        print("出力比較: 一致（数値配列は許容誤差内）\n結果: 合格")

    # 固定期待値はDecimalの精度60桁で独立計算したもの。実装から生成しない。
    identity = np.array([[0., 0., 0.], [0., 1., 0.], [0., 0., 0.]])
    sigma1 = np.array([
        [0.0751136079541115, 0.12384140315297397, 0.0751136079541115],
        [0.12384140315297397, 0.2041799555716581, 0.12384140315297397],
        [0.0751136079541115, 0.12384140315297397, 0.0751136079541115],
    ])
    sigma2 = np.array([
        [0.10186806441981629, 0.11543163961422663, 0.10186806441981629],
        [0.11543163961422663, 0.1308011838638283, 0.11543163961422663],
        [0.10186806441981629, 0.11543163961422663, 0.10186806441981629],
    ])
    sigma3 = np.array([
        [0.10699730205096371, 0.11310981661256508, 0.10699730205096371],
        [0.11310981661256508, 0.11957152534588486, 0.11310981661256508],
        [0.10699730205096371, 0.11310981661256508, 0.10699730205096371],
    ])
    # f=0.5、Zf=1、Z=2、ps=0.125ではb=D/2、sigma=2Dとなる。
    base = {"depth": 2.0, "focalLength": 0.5, "focusDistance": 1.0,
            "apertureDiameter": 1.0, "pixelSize": 0.125, "maxKernelSize": 3, "minBlurRadius": 2}

    # 個別テスト1: 合焦してsigma=0の場合、中心だけ1を返す。
    run("個別テスト", "合焦時の半径0", makeGaussianBlurKernel, dict(base, depth=1.0), identity)
    # 個別テスト2: 閾値0でもsigma=0を通常式に入れず、中心だけ1を返す。
    run("個別テスト", "閾値0かつ半径0", makeGaussianBlurKernel,
        dict(base, depth=1.0, minBlurRadius=0), identity)
    # 個別テスト3: sigma=1は閾値2未満なのでボケなしになる。
    run("個別テスト", "正の半径が閾値未満", makeGaussianBlurKernel,
        dict(base, apertureDiameter=0.5), identity)
    # 個別テスト4: sigma=2は閾値と等しいため、Gaussian計算へ進む。
    run("個別テスト", "閾値ちょうどの半径2", makeGaussianBlurKernel, base, sigma2)
    # 個別テスト5: sigma=3の既知3×3配列と比較する。
    run("個別テスト", "閾値より大きい半径3", makeGaussianBlurKernel,
        dict(base, apertureDiameter=1.5), sigma3)
    # 個別テスト6: 閾値0でsigma=1を通常のGaussianとして計算する。
    run("個別テスト", "閾値0で正の半径1", makeGaussianBlurKernel,
        dict(base, apertureDiameter=0.5, minBlurRadius=0), sigma1)
    # 個別テスト7: 最小カーネルは半径に関係なく正規化後に[[1]]となる。
    run("個別テスト", "カーネルサイズ1", makeGaussianBlurKernel,
        dict(base, maxKernelSize=1), np.array([[1.]]))
    # 個別テスト8: 末尾2引数を省略し、既定17のshapeと不変条件を確認する。
    defaults = {key: value for key, value in dict(base, depth=1.0).items()
                if key not in ("maxKernelSize", "minBlurRadius")}
    run("個別テスト", "既定の17×17と閾値", makeGaussianBlurKernel, defaults,
        {"型": "ndarray", "shape": (17, 17), "浮動小数点": True, "有限かつ非負": True, "総和": 1.0}, True)
    # 個別テスト9・10: NumPyの単精度・倍精度スカラーをそのまま入力する。
    for scalarType in (np.float32, np.float64):
        inputs = dict(base)
        for key in ("depth", "focalLength", "focusDistance", "apertureDiameter", "pixelSize"):
            inputs[key] = scalarType(inputs[key])
        run("個別テスト", scalarType.__name__ + "の光学スカラー", makeGaussianBlurKernel, inputs, sigma2)
    # 個別テスト11・12: 2直前・直後の半径で、未満と以下を区別する。
    run("個別テスト", "閾値の直前", makeGaussianBlurKernel,
        dict(base, apertureDiameter=np.nextafter(1.0, 0.0)), identity)
    run("個別テスト", "閾値の直後", makeGaussianBlurKernel,
        dict(base, apertureDiameter=np.nextafter(1.0, np.inf)), sigma2)
    # 個別テスト13・14: sigmaの二乗が極小・極大でも、等価式で有限なカーネルを得る。
    run("個別テスト", "非常に小さい正の半径", makeGaussianBlurKernel,
        dict(base, apertureDiameter=1e-200, minBlurRadius=0), identity)
    run("個別テスト", "非常に大きい有限の半径", makeGaussianBlurKernel,
        dict(base, apertureDiameter=1e200), np.full((3, 3), 1.0 / 9.0))

    # 個別テスト15: minBlurRadiusだけを省略し、既定2がsigma=1をボケなしにする。
    defaultThreshold = dict(base, apertureDiameter=0.5)
    del defaultThreshold["minBlurRadius"]
    run("個別テスト", "省略した閾値のデフォルト2", makeGaussianBlurKernel, defaultThreshold, identity)

    # 統合テスト1: 実FocalStackと画像を渡し、実装したカーネル生成へ接続する。
    # 独立したDecimal計算で候補[1,2,3]のMSEは[10,2.2035441384018838,2.2453635274327951]。
    # 深度2が最小なので、前後の区間(1,3)が返る。最終深度精度の検証とは区別する。
    stack = FocalStack(np.array([[[[1., 2.]]], [[[3., 4.]]]]),
                       0.5, np.array([1., 2.]), 1.0, 0.125)
    run("統合テスト", "グリッドサーチからの局所カーネル生成", gridSearch,
        {"AIFImage": np.array([[[5., 6.]]]), "focalStack": stack, "y": 0, "x": 1,
         "maxKernelSize": 3, "near": 1.0, "far": 3.0, "SamplingNum": 3},
        (1.0, 3.0, np.array([10.0, 2.2035441384018838, 2.2453635274327951], dtype=float)))

    # 異常系テスト: 全7引数のNoneと代表的な不適切型1種を独立に入力する。
    for key in base:
        for value in (None, "invalid"):
            kind = "int型" if key in ("maxKernelSize", "minBlurRadius") else "浮動小数点スカラー"
            message = f"{key}にNoneは指定できません" if value is None else f"{key}は{kind}である必要があります"
            run("異常系テスト", key + "の" + repr(value), makeGaussianBlurKernel,
                dict(base, **{key: value}), "TypeError: " + message)
    # 異常系テスト: 物理スカラーの正値と有限性を各入力で検証する。
    for key in ("depth", "focalLength", "focusDistance", "apertureDiameter", "pixelSize"):
        for value in (0.0, -1.0, np.nan, np.inf, -np.inf):
            message = (f"{key}は0より大きい必要があります" if np.isfinite(value)
                       else f"{key}は有限値である必要があります")
            run("異常系テスト", key + "の数値違反" + str(value), makeGaussianBlurKernel,
                dict(base, **{key: value}), "ValueError: " + message)
    # 異常系テスト: 分母の0と負値を防ぐ合焦距離の相互条件を確認する。
    for value in (0.5, 0.25):
        run("異常系テスト", "合焦距離と焦点距離の関係" + str(value), makeGaussianBlurKernel,
            dict(base, focusDistance=value), "ValueError: focusDistanceはfocalLengthより大きい必要があります")
    # 異常系テスト: カーネルサイズ・閾値の境界とbool入力を拒否する。
    for value in (0, -1, 2):
        run("異常系テスト", "カーネルサイズ違反" + str(value), makeGaussianBlurKernel,
            dict(base, maxKernelSize=value), "ValueError: maxKernelSizeは1以上の奇数である必要があります")
    run("異常系テスト", "負の最小半径閾値", makeGaussianBlurKernel,
        dict(base, minBlurRadius=-1), "ValueError: minBlurRadiusは0以上である必要があります")
    for key in ("maxKernelSize", "minBlurRadius"):
        run("異常系テスト", key + "のbool入力", makeGaussianBlurKernel,
            dict(base, **{key: True}), f"TypeError: {key}はint型である必要があります")

    print("\n集計")
    for category, count in counts.items():
        print(f"{category}: {count}/{count}件合格")
    total = sum(counts.values())
    print(f"全テスト合格: {total}/{total}")
