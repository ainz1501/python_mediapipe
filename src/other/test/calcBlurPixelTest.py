import sys
from pathlib import Path
from pprint import pformat

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.modules.depthFromDefocus import calcBlurPixel, makeGaussianBlurKernel


if __name__ == "__main__":
    counts = {"個別テスト": 0, "統合テスト": 0, "異常系テスト": 0}
    np.set_printoptions(precision=17)

    def describe(value):
        # 表示だけを整え、実際に渡す入力は変換しない。
        if isinstance(value, np.ndarray):
            return {"shape": value.shape, "要素型": str(value.dtype), "値": value.tolist()}
        return value

    def run(category, name, inputs, expected):
        counts[category] += 1
        print(f"\n[{category} {counts[category]}] {name}")
        print("対象関数: calcBlurPixel")
        print(f"概要: {name}")
        before = pformat({key: describe(value) for key, value in inputs.items()})
        print(f"入力: {before}")
        print("実行コード: calcBlurPixel(**inputs)")
        print("期待条件: 型・shape・入力保持は一致。数値はrtol=0.0、atol=1e-4。例外は型と日本語メッセージが一致")
        print(f"期待出力: {pformat(describe(expected))}")
        try:
            # 実装へ直接渡し、異常系では例外の型とメッセージも比較する。
            try:
                actual = calcBlurPixel(**inputs)
            except (TypeError, ValueError) as error:
                actual = f"{type(error).__name__}: {error}"
            print(f"実際の出力: {pformat(describe(actual))}")
            if isinstance(expected, str):
                assert actual == expected
            else:
                # 既知の積和と比較し、出力契約を全チャネルについて確認する。
                assert isinstance(actual, np.ndarray)
                assert actual.shape == (inputs["AIFImage"].shape[0],)
                assert actual.dtype == inputs["AIFImage"].dtype
                assert np.all(np.isfinite(actual)) and np.all((0 <= actual) & (actual <= 255))
                np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-4)
            assert before == pformat({key: describe(value) for key, value in inputs.items()})
        except Exception:
            print("出力比較: 不一致\n結果: 不合格")
            raise
        print("出力比較: 一致\n結果: 合格")

    image = np.arange(1, 10, dtype=float).reshape(1, 3, 3)
    kernel = np.ones((3, 3), dtype=float) / 9.0
    base = {"AIFImage": image, "blurKernel": kernel, "x": 1, "y": 1}

    # 個別テスト1: 中央の9画素の平均は45/9=5になる。
    run("個別テスト", "中央画素の既知積和", base, np.array([5.]))
    # 個別テスト2: チャネルごとに独立に集計し、順序と要素型を保持する。
    run("個別テスト", "複数チャネルの独立した積和", dict(base, AIFImage=np.concatenate([image, image * 10])), np.array([5., 50.]))
    # 個別テスト3: 右下だけ1の非対称カーネルで、反転していないことを確認する。
    asymmetric = np.zeros((3, 3), dtype=float)
    asymmetric[2, 2] = 1.0
    run("個別テスト", "非対称カーネルを反転しない", dict(base, blurKernel=asymmetric), np.array([9.]))
    # 個別テスト4: 左上では1+2+4+5だけが寄与し、画像内重みで割らない。
    run("個別テスト", "角の画像外を0として積和", dict(base, x=0, y=0), np.array([12. / 9.]))
    # 個別テスト5: xとyが異なる右辺で、座標順と0扱いを確認する。
    run("個別テスト", "右辺の座標対応", dict(base, x=2, y=1), np.array([33. / 9.]))
    # 個別テスト6: 画像より大きいカーネルも受け付け、中心以外を0扱いする。
    run("個別テスト", "1画素画像と3行3列カーネル", dict(base, AIFImage=np.array([[[9.]]]), x=0, y=0), np.array([1.]))
    # 個別テスト7: 最小の1行1列カーネルは画素値をそのまま返す。
    run("個別テスト", "最小カーネル", dict(base, blurKernel=np.ones((1, 1))), np.array([5.]))
    # 個別テスト8: 画像値の下限0を確認する。
    run("個別テスト", "全画素0", dict(base, AIFImage=np.zeros_like(image)), np.array([0.]))
    # 個別テスト9: 総和誤差を許容しても再正規化せず、上限超過のチャネルだけ切り詰める。
    run("個別テスト", "上限超過のみクリッピング", dict(base, AIFImage=np.array([[[255.]], [[100.]]]), blurKernel=np.array([[1.00005]]), x=0, y=0), np.array([255., 100.005]))
    # 個別テスト10: 総和が1より小さくても許容範囲なら値を保持する。
    run("個別テスト", "総和が1未満の許容誤差", dict(base, AIFImage=np.array([[[100.]]]), blurKernel=np.array([[0.99995]]), x=0, y=0), np.array([99.995]))
    # 個別テスト11: 上限255と一致する入力を確認する。
    run("個別テスト", "上限255と一致", dict(base, AIFImage=np.array([[[255.]]]), blurKernel=np.ones((1, 1)), x=0, y=0), np.array([255.]))

    # 統合テスト1: 実際の合焦カーネルを生成し、画像の中央値を復元する。
    identity = makeGaussianBlurKernel(1.0, 0.5, 1.0, 1.0, 1.0, 3)
    run("統合テスト", "合焦カーネル生成から画素計算", dict(base, blurKernel=identity), np.array([5.]))
    # 統合テスト2: sigma=2の対称な実カーネルと一次勾配画像の中央値は5になる。
    gaussian = makeGaussianBlurKernel(4.0, 1.0, 2.0, 2.0, 0.25, 3)
    run("統合テスト", "Gaussianカーネル生成から既知中央値", dict(base, blurKernel=gaussian), np.array([5.]))

    # 異常系テスト1以降: 引数ごとにNoneと不適切な型1種類を直接渡す。
    for key in base:
        for value in (None, "不正"):
            if key in ("x", "y"):
                message = f"{key}はint型である必要があります"
            else:
                message = f"{key}にNoneは指定できません" if value is None else f"{key}はnp.ndarray型である必要があります"
            run("異常系テスト", f"{key}の{value!r}", dict(base, **{key: value}), "TypeError: " + message)

    # 異常系テスト: 配列の要素型・次元・各空軸・非有限値を1条件ずつ確認する。
    for key in ("AIFImage", "blurKernel"):
        normal = base[key]
        shape = "(C, H, W)" if key == "AIFImage" else "(N, N)"
        cases = [("整数要素", normal.astype(int), "TypeError", f"{key}の要素は浮動小数点型である必要があります"),
                 ("次元違い", normal[np.newaxis], "ValueError", f"{key}は{shape}の形状である必要があります")]
        for axis in range(normal.ndim):
            emptyShape = list(normal.shape)
            emptyShape[axis] = 0
            cases.append((f"空軸{axis}", np.empty(emptyShape, dtype=float), "ValueError", f"{key}の各軸は1以上である必要があります"))
        for value in (np.nan, np.inf, -np.inf):
            array = normal.copy()
            array.flat[0] = value
            cases.append((f"非有限値{value}", array, "ValueError", f"{key}の要素は有限値である必要があります"))
        for name, value, exception, message in cases:
            run("異常系テスト", key + "の" + name, dict(base, **{key: value}), f"{exception}: {message}")

    # 異常系テスト: その他は正常のまま、画像値・カーネル形状・重み・座標を検証する。
    cases = []
    for value in (-0.1, 255.1):
        array = image.copy()
        array.flat[0] = value
        cases.append(("画像値域" + str(value), "AIFImage", array, "ValueError", "AIFImageの値は0以上255以下である必要があります"))
    for array in (np.ones((1, 3)) / 3., np.ones((2, 2)) / 4.):
        cases.append(("カーネル形状" + str(array.shape), "blurKernel", array, "ValueError", "blurKernelは一辺が奇数の正方形である必要があります"))
    negative = np.zeros((3, 3))
    negative[1, 1], negative[0, 0] = 1.1, -0.1
    cases.append(("負の重み", "blurKernel", negative, "ValueError", "blurKernelの値は0以上である必要があります"))
    for total in (0.9998, 1.0002):
        cases.append(("カーネル総和" + str(total), "blurKernel", np.array([[total]]), "ValueError", "blurKernelの総和は許容誤差1e-4以内で1である必要があります"))
    for key in ("x", "y"):
        for value in (-1, 3):
            cases.append((key + "の範囲" + str(value), key, value, "ValueError", f"{key}は0以上対応する画像サイズ未満である必要があります"))
        cases.append((key + "のbool", key, True, "TypeError", f"{key}はint型である必要があります"))
    for name, key, value, exception, message in cases:
        run("異常系テスト", name, dict(base, **{key: value}), f"{exception}: {message}")

    print("\n集計")
    for category, count in counts.items():
        print(f"{category}: {count}/{count}件合格")
    total = sum(counts.values())
    print(f"全テスト合格: {total}/{total}")
