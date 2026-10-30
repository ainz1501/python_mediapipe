import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.modules.depthFromDefocus import (
    calcTotalCost, determineLabelsByAlphaExpansion, initAIFImage, FocalStack,
)


if __name__ == "__main__":
    np.set_printoptions(precision=17, threshold=sys.maxsize)
    counts = {"個別テスト": 0, "統合テスト": 0, "異常系テスト": 0}

    def run(category, name, function, inputs, expected):
        # 実関数へ入力を直接渡し、未加工の出力または例外を固定期待値と比較する。
        counts[category] += 1
        print(f"\n[{category} {counts[category]}] {name}")
        print(f"対象関数: {function.__name__}")
        print(f"概要: {name}を既知出力と比較する")
        displayedInputs = {key: vars(value) if isinstance(value, FocalStack) else value
                           for key, value in inputs.items()}
        print(f"入力: {displayedInputs!r}")
        print(f"実行コード: {function.__name__}(**inputs)")
        print("期待条件: 型・shape・整数・例外は一致、浮動小数点はrtol=0、atol=1e-4、入力変更なし")
        print(f"期待出力: {expected!r}")
        originals = {key: value.copy() for key, value in inputs.items()
                     if isinstance(value, np.ndarray)}
        try:
            if isinstance(expected, str):
                # エラーは例外型と日本語メッセージを合わせて完全一致で判定する。
                try:
                    actual = function(**inputs)
                except (TypeError, ValueError) as error:
                    actual = f"{type(error).__name__}: {error}"
                print(f"実際の出力: {actual!r}")
                assert actual == expected
            else:
                actual = function(**inputs)
                print(f"実際の出力: {actual!r}")
                if isinstance(expected, np.ndarray):
                    assert isinstance(actual, np.ndarray)
                    assert actual.shape == expected.shape
                    assert actual.dtype.kind == expected.dtype.kind
                    np.testing.assert_array_equal(actual, expected)
                else:
                    assert type(actual) is float
                    print(f"絶対誤差: {abs(actual - expected):.17g}")
                    np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-4)
            # 正常・異常いずれの経路でも呼び出し前後の入力を比較する。
            for key, value in originals.items():
                np.testing.assert_array_equal(inputs[key], value)
        except Exception:
            print("出力比較: 不一致\n結果: 不合格")
            raise
        print("出力比較: 一致\n結果: 合格")

    data = np.array([[[1., 2.], [3., 4.]], [[4., 3.], [2., 1.]]])

    # 個別テスト1〜5: 仕様書のデータ項・平滑化項・重みの5つの既知出力を検証する。
    # 個別テスト6: uint8ラベルの差でも符号なし減算の桁あふれが起きないことを確認する。
    cases = [
        ("初期ラベル", data, np.array([[0, 0], [0, 0]]), 0.04, 10.0),
        ("仮置きラベル", data, np.array([[0, 0], [1, 1]]), 0.04, 6.08),
        ("隣接組を重複しない", data, np.array([[0, 1], [1, 0]]), 0.04, 10.16),
        ("重み0", data, np.array([[0, 0], [1, 1]]), 0.0, 6.0),
        ("引数の重み0.5", data, np.array([[0, 0], [1, 1]]), 0.5, 7.0),
        ("符号なしラベル", data, np.array([[0, 1], [1, 0]], dtype=np.uint8), 0.04, 10.16),
        # 個別テスト7: 1画素では隣接画素組がない。
        ("1画素", np.array([[[2.]], [[1.]]]), np.array([[1]]), 0.04, 1.0),
        # 個別テスト8: 1行では右隣だけを数える。
        ("1行", np.array([[[1., 2.]], [[4., 1.]]]), np.array([[0, 1]]), 0.04, 2.04),
        # 個別テスト9: 1列では下隣だけを数える。
        ("1列", np.array([[[1.], [2.]], [[4.], [1.]]]), np.array([[0], [1]]), 0.04, 2.04),
        # 個別テスト10: 非負制限のないデータコストは負値も許容する。
        ("負のデータコスト", np.array([[[-2.]]], dtype=np.float32), np.array([[0]]), 0.04, -2.0),
    ]
    for name, values, labels, weight, expected in cases:
        run("個別テスト", name, calcTotalCost,
            {"dataCost": values, "labelMap": labels, "smoothnessWeight": weight}, expected)

    # 統合テスト1: 親関数から実際の総コスト計算を使用して、既知の更新を採用する。
    run("統合テスト", "親関数で既知の更新を採用", determineLabelsByAlphaExpansion,
        {"dataCost": data, "smoothnessWeight": 0.04}, np.array([[0, 0], [1, 1]]))

    target = calcTotalCost
    valid = {"dataCost": data, "labelMap": np.array([[0, 0], [1, 1]]), "smoothnessWeight": 0.04}

    # 異常系テスト1〜10: dataCostのNone・代表型1種・要素型・次元・各空軸・非有限値を個別確認する。
    invalid = [
        ("dataCostがNone", "dataCost", None, "TypeError: dataCostにNoneは指定できません"),
        ("dataCostがstr", "dataCost", "data", "TypeError: dataCostはnp.ndarray型である必要があります"),
        ("dataCostの整数要素", "dataCost", np.ones((2, 2, 2), dtype=int),
         "TypeError: dataCostの要素は浮動小数点型である必要があります"),
        ("dataCostの不正次元", "dataCost", np.zeros((2, 2)),
         "ValueError: dataCostは(K, H, W)の形状である必要があります"),
    ]
    for name, shape in [("Kが0", (0, 2, 2)), ("Hが0", (2, 0, 2)), ("Wが0", (2, 2, 0))]:
        invalid.append((name, "dataCost", np.empty(shape),
                        "ValueError: K、H、Wは全て1以上である必要があります"))
    for name, value in [("NaN", np.nan), ("正の無限大", np.inf), ("負の無限大", -np.inf)]:
        values = data.copy()
        values[0, 0, 0] = value
        invalid.append(("dataCostが" + name, "dataCost", values,
                        "ValueError: dataCostの要素は有限値である必要があります"))
    # 異常系テスト11〜16: 重みのNone・代表型1種・負値・NaN・正負の無限大を個別確認する。
    invalid.extend([
        ("重みがNone", "smoothnessWeight", None, "TypeError: smoothnessWeightにNoneは指定できません"),
        ("重みがstr", "smoothnessWeight", "weight", "TypeError: smoothnessWeightはfloat型である必要があります"),
        ("重みが負", "smoothnessWeight", -0.1, "ValueError: smoothnessWeightは0以上である必要があります"),
    ])
    for name, value in [("NaN", np.nan), ("正の無限大", np.inf), ("負の無限大", -np.inf)]:
        invalid.append(("重みが" + name, "smoothnessWeight", value,
                        "ValueError: smoothnessWeightは有限値である必要があります"))

    # 異常系テスト17〜24: ラベルの型・次元・画像サイズ・有効範囲を個別に違反させる。
    invalid.extend([
        ("ラベルがNone", "labelMap", None, "TypeError: labelMapにNoneは指定できません"),
        ("ラベルがstr", "labelMap", "labels", "TypeError: labelMapはnp.ndarray型である必要があります"),
        ("ラベルの浮動小数点要素", "labelMap", np.zeros((2, 2)),
         "TypeError: labelMapの要素は整数型である必要があります"),
        ("ラベルの不正次元", "labelMap", np.zeros((1, 2, 2), dtype=int),
         "ValueError: labelMapは(H, W)の形状である必要があります"),
        ("ラベルの高さ不一致", "labelMap", np.zeros((1, 2), dtype=int),
         "ValueError: labelMapのshapeはdataCostの(H, W)と一致する必要があります"),
        ("ラベルの幅不一致", "labelMap", np.zeros((2, 1), dtype=int),
         "ValueError: labelMapのshapeはdataCostの(H, W)と一致する必要があります"),
        ("負のラベル", "labelMap", np.array([[-1, 0], [0, 0]]),
         "ValueError: ラベルは0以上K - 1以下である必要があります"),
        ("K以上のラベル", "labelMap", np.array([[2, 0], [0, 0]]),
         "ValueError: ラベルは0以上K - 1以下である必要があります"),
    ])

    for name, argument, value, expected in invalid:
        # 確認対象の1引数だけ不正にし、他の入力は仕様を満たす値にする。
        inputs = valid.copy()
        inputs[argument] = value
        run("異常系テスト", name, target, inputs, expected)

    print("\n集計")
    for category, count in counts.items():
        print(f"{category}: {count}/{count}件合格")
    total = sum(counts.values())
    print(f"全テスト合格: {total}/{total}")
