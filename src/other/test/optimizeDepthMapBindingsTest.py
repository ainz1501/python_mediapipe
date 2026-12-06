"""実C++拡張の深度最適化5出力とcv::Range用の寸法検証を確認する。"""
import os
from pathlib import Path
import sys
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, os.environ.get("DFD_BINDINGS_MODULE_DIR", str(PROJECT_ROOT / "src/convertC++")))
import dfd_cpp as dfd


def main():
    # 正常入力は単位カーネルとなる画素幅1、1画像・1チャネル・2×3とする。
    image = np.zeros((1, 2, 3), dtype=np.float64)
    images = np.array([[[[0., 1., 0.], [1., 0., 1.]]]])
    stack = dfd.FocalStack(images, 0.05, np.array([1.]), 0.01, 1.)
    expected = (np.array([[0.13819660112501053, 0.1, 0.13819660112501053], [0.1, 0.13819660112501053, 0.1]]),
                0.1, 0.2, 1., np.array([[1., 100., 1.], [100., 1., 100.]]))
    counts = {"個別テスト": 0, "異常系テスト": 0}
    def finish():
        print(f"個別テスト: {counts['個別テスト']}/2件合格\n統合テスト: 0/0件合格\n異常系テスト: {counts['異常系テスト']}/4件合格\n全体: {sum(counts.values())}/6件合格")
        return 0 if sum(counts.values()) == 6 else 1
    # [個別テスト 1] _optimizeDepthMap: 並列C++実装を直接呼び、全5出力を既知値と比較する。
    print("[個別テスト 1] Pythonから並列深度最適化\n対象関数: _optimizeDepthMap\n概要: 5出力と画素の対応を確認")
    print("入力 AIFImage:", image, "\n焦点スタック:", images, "\n光学値: f=0.05,focus=[1],aperture=0.01,pixelSize=1")
    print("実行したコード: dfd._optimizeDepthMap(image,stack)\n期待条件: 5要素tuple、行列shape・dtype、既知値rtol=0,atol=1e-4、反復回数完全一致、全入力保持\n期待出力:", expected)
    try:
        actual = dfd._optimizeDepthMap(image, stack)
        print("実際の出力:", actual)
        assert isinstance(actual, tuple) and len(actual) == 5
        for index in (0, 4):
            assert isinstance(actual[index], np.ndarray) and actual[index].shape == (2, 3) and actual[index].dtype == np.float64
        for index in (1, 2, 3):
            assert type(actual[index]) is float
        for index in range(4):
            np.testing.assert_allclose(actual[index], expected[index], rtol=0., atol=1e-4)
        np.testing.assert_array_equal(actual[4], expected[4])
        np.testing.assert_array_equal(stack.img, images)
        np.testing.assert_array_equal(image, np.zeros((1, 2, 3)))
    except Exception as error:
        print("実際の不一致:", repr(error), "\n期待出力との比較: 不一致\n[個別テスト 1] 不合格")
        return finish()
    counts["個別テスト"] += 1
    print("期待出力との比較: 一致\n[個別テスト 1] 合格")
    # [個別テスト 2] _alternatingMinimization: 最終深度更新から反復回数行列を受け取る実接続を確認する。
    expected_parent = (expected[0], images[0], images[0].reshape(1, 6), images[0].reshape(1, 6), 0., expected[4])
    print("[個別テスト 2] 交互最適化の6出力\n対象関数: _alternatingMinimization\n概要: 最後の深度更新の反復行列と6出力の既知値")
    print("入力 AIFImage:", image, "\n焦点スタック:", images, "\n光学値: f=0.05,focus=[1],aperture=0.01,pixelSize=1")
    print("実行したコード: dfd._alternatingMinimization(image,stack)\n期待条件: 6要素tuple、既知値atol=1e-4,rtol=0、反復行列は完全一致\n期待出力:", expected_parent)
    try:
        actual_parent = dfd._alternatingMinimization(image, stack)
        print("実際の出力:", actual_parent)
        assert isinstance(actual_parent, tuple) and len(actual_parent) == 6
        for index in range(5):
            np.testing.assert_allclose(actual_parent[index], expected_parent[index], rtol=0., atol=1e-4)
        assert isinstance(actual_parent[5], np.ndarray) and actual_parent[5].shape == (2, 3) and actual_parent[5].dtype == np.float64
        np.testing.assert_array_equal(actual_parent[5], expected_parent[5])
    except Exception as error:
        print("実際の不一致:", repr(error), "\n期待出力との比較: 不一致\n[個別テスト 2] 不合格")
        return finish()
    counts["個別テスト"] += 1
    print("期待出力との比較: 一致\n[個別テスト 2] 合格")
    message = "画像の高さと幅は正で、画素数はintの最大値以下である必要があります"
    # [異常系テスト 1〜4] 型と各空軸を1項目ずつ不正にして、実C++関数の例外を確認する。
    for number, name, invalid, shape, error_type in [(1, "None画像", None, None, TypeError), (2, "辞書型画像", {"invalid": 1}, None, TypeError),
                                                   (3, "高さ0", image, (1, 1, 0, 1), ValueError), (4, "幅0", image, (1, 1, 1, 0), ValueError)]:
        current = dfd.FocalStack(images, 0.05, np.array([1.]), 0.01, 1.)
        if shape is not None:
            # 異常な入力を準備するだけで、実装・関数・実行中の戻り値は差し替えない。
            current.img = np.empty(shape, dtype=np.float64)
        print(f"[異常系テスト {number}] {name}\n対象関数: _optimizeDepthMap\n概要: 入力の独立した違反を確認")
        print("入力 AIFImage:", invalid, "\n焦点スタックshape:", current.img.shape)
        print("実行したコード: dfd._optimizeDepthMap(invalid,current)\n期待条件: 規定の例外\n期待出力:", error_type.__name__, message if error_type is ValueError else "（pybind11の型変換エラー）")
        try:
            actual = dfd._optimizeDepthMap(invalid, current)
            print("実際の出力:", actual)
            raise AssertionError("例外が発生しませんでした")
        except error_type as error:
            print("実際の出力:", type(error).__name__, str(error))
            if error_type is ValueError and str(error) != message:
                print(f"期待出力との比較: 不一致\n[異常系テスト {number}] 不合格")
                return finish()
        except Exception as error:
            print("実際の出力:", repr(error), f"\n期待出力との比較: 不一致\n[異常系テスト {number}] 不合格")
            return finish()
        counts["異常系テスト"] += 1
        print(f"期待出力との比較: 一致\n[異常系テスト {number}] 合格")
    return finish()


if __name__ == "__main__":
    raise SystemExit(main())
