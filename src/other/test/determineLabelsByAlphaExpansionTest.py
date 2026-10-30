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

    # 個別テスト1: K=1では全画素の初期ラベル0を維持する。
    # 個別テスト2: 既知入力では総コスト10.0から6.08へ減少するラベルを採用する。
    # 個別テスト3: データコスト同値の画素は変更せず、小さい画素だけを更新する。
    # 個別テスト4: データ項が改善しても総コストが増加する場合は更新しない。
    # 個別テスト5: 総コストが同値の場合も更新しない。
    # 個別テスト6: ラベル1の更新を拒否した後もラベル2を処理する。
    # 個別テスト7: 負のデータコストとfloat32入力を許容する。
    cases = [
        ("ラベル数1", np.zeros((1, 2, 2)), 0.04, [[0, 0], [0, 0]]),
        ("総コスト減少を採用", data, 0.04, [[0, 0], [1, 1]]),
        ("画素の同値は維持", np.array([[[0., 1.]], [[0., 0.]]]), 0.0, [[0, 1]]),
        ("総コスト増加を拒否", np.array([[[1., 1.]], [[0., 2.]]]), 2.0, [[0, 0]]),
        ("総コスト同値を拒否", np.array([[[1., 1.]], [[0., 2.]]]), 1.0, [[0, 0]]),
        ("全候補ラベルを処理", np.array([[[1., 1.]], [[0., 2.]], [[0., 0.]]]), 2.0, [[2, 2]]),
        ("負値・単精度", np.array([[[-1., -2.]], [[-2., -1.]]], dtype=np.float32), 0.0, [[1, 0]]),
    ]
    for name, values, weight, labels in cases:
        run("個別テスト", name, determineLabelsByAlphaExpansion,
            {"dataCost": values, "smoothnessWeight": weight}, np.array(labels, dtype=int))

    # 統合テスト1: 実際の画像から勾配・集約・ラベル決定・画素選択を行う。
    stack = FocalStack(np.array([[[[0., 0.]]], [[[255., 255.]]]]),
                       0.05, np.array([1., 2.]), 0.01, 0.000005)
    print(f"入力焦点スタック全属性: {vars(stack)!r}")
    run("統合テスト", "ラベル1の画素を選択", initAIFImage,
        {"focalStack": stack}, np.array([[[255., 255.]]]))

    target = determineLabelsByAlphaExpansion
    valid = {"dataCost": data, "smoothnessWeight": 0.04}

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
