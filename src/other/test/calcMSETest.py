import sys
from pathlib import Path
from pprint import pformat

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.modules.depthFromDefocus import FocalStack, calcMSE


if __name__ == "__main__":
    counts = {"個別テスト": 0, "統合テスト": 0, "異常系テスト": 0}

    def describe(value):
        # 表示専用。実関数へ渡す配列は変換しない。
        if isinstance(value, np.ndarray):
            return {"shape": value.shape, "要素型": str(value.dtype), "値": value.tolist()}
        return value

    def run(category, name, inputs, expected):
        counts[category] += 1
        print(f"\n[{category} {counts[category]}] {name}")
        print("対象関数: calcMSE")
        print(f"概要: {name}")
        before = pformat({key: describe(value) for key, value in inputs.items()})
        print(f"入力: {before}")
        print("実行コード: calcMSE(**inputs)")
        print("期待条件: type(出力) is float、有限かつ0以上。rtol=0.0、atol=1e-4。例外は型と日本語メッセージが一致。入力を保持")
        print(f"期待出力: {expected!r}")
        try:
            # 正常入力・不正入力とも実際の関数へ直接渡す。
            try:
                actual = calcMSE(**inputs)
            except (TypeError, ValueError) as error:
                actual = f"{type(error).__name__}: {error}"
            print(f"実際の出力: {actual!r}")
            if isinstance(expected, str):
                assert actual == expected
            else:
                # 固定の既知値と比較し、スカラーの型・非負・有限性も検証する。
                assert type(actual) is float
                assert np.isfinite(actual) and actual >= 0.0
                np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-4)
            assert before == pformat({key: describe(value) for key, value in inputs.items()})
        except Exception:
            print("出力比較: 不一致\n結果: 不合格")
            raise
        print("出力比較: 一致\n結果: 合格")

    # 個別テスト1・2: 同じ全要素のMSE=0を、順方向と入力入替えで検証する。
    # 個別テスト3・4: 長方形の二乗誤差総和10を6要素で割る。
    # 個別テスト5・6: 1要素の差-3を二乗すると9になる。
    # 個別テスト7・8: 小数の二乗誤差総和0.5を2要素で割る。
    # 個別テスト9・10: 全要素0のMSE=0を確認する。
    # 個別テスト11・12: 画像値の両端0と255を許容する。
    # 個別テスト13・14: 対象画素の2画像・2チャネルを全4要素で集約する。
    # 個別テスト15・16: 最大の差255を二乗した65025を返し、正規化しないことを確認する。
    cases = [
        ("全要素一致", [[1., 2.], [3., 4.]], [[1., 2.], [3., 4.]], 0.0),
        ("複数チャネル・長方形", [[1., 2., 3.], [4., 5., 6.]], [[0., 2., 4.], [2., 5., 8.]], 1.6666666666666667),
        ("1要素", [[2.]], [[5.]], 9.0),
        ("小数の差", [[1.5, 2.5]], [[1., 2.]], 0.25),
        ("全要素0", [[0., 0.]], [[0., 0.]], 0.0),
        ("値域の両端", [[0., 255.]], [[0., 255.]], 0.0),
        ("対象画素1点・2画像2チャネル", [[1., 2.], [3., 4.]], [[1., 0.], [2., 4.]], 1.25),
        ("値域の最大差", [[0., 255.]], [[255., 0.]], 65025.0),
    ]
    for name, generated, original, expected in cases:
        left = np.array(generated, dtype=float)
        right = np.array(original, dtype=float)
        run("個別テスト", name, {"blurStack": left, "allImg": right}, expected)
        run("個別テスト", name + "・入力入替え", {"blurStack": right, "allImg": left}, expected)

    # 統合テスト1: 実際のFocalStackで連結した(C,KHW)をそのまま入力する。
    images = np.array([[[[1., 2.]], [[3., 4.]]], [[[5., 6.]], [[7., 8.]]]], dtype=float)
    stack = FocalStack(images, 0.05, np.array([1., 2.], dtype=float), 0.01, 0.000005)
    run("統合テスト", "焦点スタックの連結行列からMSEを計算",
        {"blurStack": np.array([[1., 3., 5., 7.], [2., 4., 6., 8.]], dtype=float), "allImg": stack.allImg}, 0.5)

    base = {"blurStack": np.array([[1., 2.], [3., 4.]], dtype=float),
            "allImg": np.array([[1., 2.], [3., 4.]], dtype=float)}
    # 異常系テスト1〜4: 各入力のNoneと不適切な型1種類を検証する。
    for key in base:
        for value in (None, "不正"):
            message = f"{key}にNoneは指定できません" if value is None else f"{key}はnp.ndarray型である必要があります"
            run("異常系テスト", f"{key}の{value!r}", dict(base, **{key: value}), "TypeError: " + message)

    # 異常系テスト5〜18: 要素型・次元・非有限値・値域を1条件ずつ不正にする。
    for key in base:
        cases = [
            ("整数要素", np.ones((2, 2), dtype=int), "TypeError", f"{key}の要素は浮動小数点型である必要があります"),
            ("次元違い", np.ones((2,), dtype=float), "ValueError", f"{key}は(C, N)の形状である必要があります"),
        ]
        for name, value in (("NaN", np.nan), ("正の無限大", np.inf), ("負の無限大", -np.inf),
                            ("負値", -0.1), ("255超過", 255.1)):
            array = base[key].copy()
            array[0, 0] = value
            message = f"{key}の要素は有限値である必要があります" if not np.isfinite(value) else f"{key}の値は0以上255以下である必要があります"
            cases.append((name, array, "ValueError", message))
        for name, value, exception, message in cases:
            run("異常系テスト", key + "の" + name, dict(base, **{key: value}), f"{exception}: {message}")

    # 異常系テスト19・20: shapeは一致させ、空の行と列だけを不正にする。
    for shape in ((0, 2), (2, 0)):
        run("異常系テスト", "空軸" + str(shape),
            {key: np.empty(shape, dtype=float) for key in base},
            "ValueError: チャネル数と連結画素数はともに1以上である必要があります")
    # 異常系テスト21〜24: 各引数の空軸検証に到達するよう、片側だけ空の場合も入力する。
    for key in base:
        for shape in ((0, 2), (2, 0)):
            run("異常系テスト", key + "のみ空軸" + str(shape), dict(base, **{key: np.empty(shape, dtype=float)}),
                "ValueError: チャネル数と連結画素数はともに1以上である必要があります")

    # 異常系テスト25〜28: 行数または列数だけが異なる場合、ブロードキャストせず拒否する。
    for key in base:
        for shape in ((1, 2), (2, 1)):
            run("異常系テスト", key + "のshape不一致" + str(shape), dict(base, **{key: np.ones(shape, dtype=float)}),
                "ValueError: blurStackとallImgのshapeは一致する必要があります")

    print("\n集計")
    for category, count in counts.items():
        print(f"{category}: {count}/{count}件合格")
    total = sum(counts.values())
    print(f"全テスト合格: {total}/{total}")
