"""実際のPython拡張モジュールの公開APIとNumPy変換を確認する。"""
import ast
import json
import os
from pathlib import Path
import re
import sys
import tempfile

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODULE_DIRECTORY = Path(os.environ.get("DFD_BINDINGS_MODULE_DIR", PROJECT_ROOT / "src/convertC++"))
sys.path.insert(0, str(MODULE_DIRECTORY))
import dfd_cpp as dfd

ROOT_NAMES = [
    "_makeGaussianWeight", "_calcGaussianWeightedSharpness", "_calcPixelGradientStrength",
    "_calcDataCost", "_calcTotalCost", "_determineLabelsByAlphaExpansion", "_initAIFImage",
    "_calcMSE", "_calcBlurPixel", "_makeGaussianBlurKernel", "_gridSearch", "_calcDepthMSE",
    "_goldenSectionSearch", "_optimizeDepthMap", "_makeGaussianFullKernel", "_calcFISTAUpdate",
    "_calcLipschitz", "_FISTA", "_optimizeAIFImage", "_alternatingMinimization", "depthFromDefocus",
]
INPUT_NAMES = ["loadImagesFromDirectory", "loadOpticalParametersFromDirectory", "makeVirtualFocalStackImages"]


def compare(actual, expected):
    """期待値を固定して比較する。実装の置換や戻り値の変更は行わない。"""
    if isinstance(expected, tuple):
        assert isinstance(actual, tuple) and len(actual) == len(expected)
        for a, e in zip(actual, expected):
            compare(a, e)
    elif isinstance(expected, np.ndarray):
        assert isinstance(actual, np.ndarray) and actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-4)
    elif isinstance(expected, float):
        assert isinstance(actual, float) and np.isfinite(actual)
        assert abs(actual - expected) <= 1e-4
    else:
        assert actual == expected


def finite_tuple(actual, count):
    """未知の最適解は推測せず、公開された戻り値の個数と有限性を確認する。"""
    assert isinstance(actual, tuple) and len(actual) == count
    for value in actual:
        assert np.isfinite(value).all()


def main():
    counts = {"個別テスト": 0, "統合テスト": 0, "異常系テスト": 0}
    totals = {"個別テスト": 0, "統合テスト": 0, "異常系テスト": 0}
    cases = []
    parent = PROJECT_ROOT / "data/test_inputs/dfdBindings"
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as directory:
        path = Path(directory)
        # 入力準備: 各数値は手計算できる1画素2チャネル。探索結果は単位カーネル条件で既知。
        image = np.array([[[2.0]], [[6.0]]])
        images = image[np.newaxis, ...].copy()
        focus = np.array([1.0])
        stack = dfd.FocalStack(images, 0.05, focus, 0.01, 1.0)
        identity = np.ones((1, 1), dtype=np.float64)
        integer_zero = np.zeros((1, 1), dtype=np.int32)
        weight = np.array([[0.011343736558495, 0.083819505802211, 0.011343736558495],
                           [0.083819505802211, 0.619347030557177, 0.083819505802211],
                           [0.011343736558495, 0.083819505802211, 0.011343736558495]])

        def add(category, target, name, inputs, code, execute, expected=None, validate=None, error=None):
            # 対象・入力・期待値をケース登録し、後で一括実行する。関数の差し替えはしない。
            totals[category] += 1
            cases.append((category, totals[category], target, name, inputs, code, execute, expected, validate, error))

        # [個別テスト 1] 全公開名とスタブの名前・キーワード引数を照合する。
        def check_api():
            assert not hasattr(dfd, "makeGaussianWeight")
            assert hasattr(dfd, "Output")
            tree = ast.parse((PROJECT_ROOT / "src/convertC++/dfd_cpp.pyi").read_text())
            roots = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
            inputs = {n.name: n for n in next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Input").body if isinstance(n, ast.FunctionDef)}
            assert set(roots) == set(ROOT_NAMES) and set(inputs) == set(INPUT_NAMES)
            for container, names, declarations in [(dfd, ROOT_NAMES, roots), (dfd.Input, INPUT_NAMES, inputs)]:
                for name in names:
                    function = getattr(container, name)
                    assert callable(function)
                    assert [a.arg for a in declarations[name].args.args] == re.findall(r"(?:\(|, )(\w+):", function.__doc__.splitlines()[0])
            return len(roots) + len(inputs)
        add("個別テスト", "dfd_cpp全公開API", "24関数と補完情報の一致", ROOT_NAMES + INPUT_NAMES,
            "各公開関数とdfd_cpp.pyiの名前・引数を比較", check_api, 24)
        # [個別テスト 2〜20] 全ての補助関数へ既知入力を直接渡す。
        add("個別テスト", "_makeGaussianWeight", "Gaussian既知値", 0.5, "dfd._makeGaussianWeight(mu=0.5)", lambda: dfd._makeGaussianWeight(mu=0.5), weight)
        add("個別テスト", "_calcGaussianWeightedSharpness", "1画素集約", identity, "dfd._calcGaussianWeightedSharpness(identity, mu=0.5)", lambda: dfd._calcGaussianWeightedSharpness(identity, mu=0.5), (np.array([[weight[1, 1]]]), weight))
        normalized = np.zeros((2, 1, 1), dtype=np.float64)
        add("個別テスト", "_calcPixelGradientStrength", "Tensor3の5戻り値", normalized, "dfd._calcPixelGradientStrength(normalized)", lambda: dfd._calcPixelGradientStrength(normalized), (identity, np.zeros((1, 1)), normalized, normalized, normalized))
        add("個別テスト", "_calcDataCost", "Tensor4と独自クラス入力", images, "dfd._calcDataCost(stack)", lambda: dfd._calcDataCost(stack), (np.full((1, 1, 1), 0.0010249605261629328), np.full((1, 1), 0.0010249605261629328)))
        cost = np.array([[[1.0]], [[2.0]]])
        add("個別テスト", "_calcTotalCost", "整数ラベル入力", (cost, integer_zero, 0.04), "dfd._calcTotalCost(cost, integer_zero, 0.04)", lambda: dfd._calcTotalCost(cost, integer_zero, 0.04), (1.0, 1.0, 0.0))
        add("個別テスト", "_determineLabelsByAlphaExpansion", "ラベルとコスト", cost, "dfd._determineLabelsByAlphaExpansion(cost, 0.04)", lambda: dfd._determineLabelsByAlphaExpansion(cost, 0.04), (integer_zero, 1.0))
        add("個別テスト", "_initAIFImage", "既定引数と初期画像", images, "dfd._initAIFImage(stack)", lambda: dfd._initAIFImage(stack), (image, integer_zero))
        add("個別テスト", "_calcMSE", "MSE・誤差・整数個数", (np.array([[2.0, 4.0]]), np.array([[1.0, 2.0]])), "dfd._calcMSE([[2,4]], [[1,2]])", lambda: dfd._calcMSE([[2, 4]], [[1, 2]]), (2.5, np.array([[1.0, 2.0]]), 2))
        add("個別テスト", "_calcBlurPixel", "Tensor3のチャネル順", image, "dfd._calcBlurPixel(image, identity, x=0, y=0)", lambda: dfd._calcBlurPixel(image, identity, x=0, y=0), np.array([2.0, 6.0]))
        add("個別テスト", "_makeGaussianBlurKernel", "カーネル4戻り値", (1.0, 0.05, 1.0, 0.01, 1.0, 1), "dfd._makeGaussianBlurKernel(1,0.05,1,0.01,1,maxKernelSize=1)", lambda: dfd._makeGaussianBlurKernel(1, 0.05, 1, 0.01, 1, maxKernelSize=1), (identity, 0.0, 0.0, identity))
        add("個別テスト", "_gridSearch", "候補配列と画素行列", image, "dfd._gridSearch(image,stack,0,0,maxKernelSize=1,near=0.1,far=0.2,SamplingNum=2)", lambda: dfd._gridSearch(image, stack, 0, 0, maxKernelSize=1, near=0.1, far=0.2, SamplingNum=2), (0.1, 0.2, np.array([[2.0, 6.0]]), np.array([[2.0, 6.0]]), np.zeros(2), np.array([0.1, 0.2])))
        add("個別テスト", "_calcDepthMSE", "既知の誤差0", image, "dfd._calcDepthMSE(1.0,image,stack,0,0)", lambda: dfd._calcDepthMSE(1.0, image, stack, 0, 0), 0.0)
        def check_golden(result):
            finite_tuple(result, 9)
            compare(result[0], 0.13819660112501053)
            compare(result[1], 1.618033988749895)
            compare(result[6:8], (0.0, 0.0))
            assert type(result[8]) is int and result[8] == 1
        add("個別テスト", "_goldenSectionSearch", "黄金分割9戻り値と既定引数", image, "dfd._goldenSectionSearch(0.1,0.2,image,stack,0,0)", lambda: dfd._goldenSectionSearch(0.1, 0.2, image, stack, 0, 0), "9要素tuple、深度0.13819660112501053、phi=1.618033988749895、MSE=0、iterationCount=1", check_golden)
        add("個別テスト", "_optimizeDepthMap", "5戻り値", image, "dfd._optimizeDepthMap(image,stack)", lambda: dfd._optimizeDepthMap(image, stack), (np.array([[0.13819660112501053]]), 0.1, 0.2, 0.0, identity))
        add("個別テスト", "_makeGaussianFullKernel", "全体カーネル", identity, "dfd._makeGaussianFullKernel(identity,stack,maxKernelSize=1)", lambda: dfd._makeGaussianFullKernel(identity, stack, maxKernelSize=1), identity)
        zero = np.zeros(1)
        add("個別テスト", "_calcFISTAUpdate", "6戻り値の変換", image, "dfd._calcFISTAUpdate(image,identity,image,0.5)", lambda: dfd._calcFISTAUpdate(image, identity, image, 0.5), (image, np.array([6.0]), np.array([6.0]), zero, zero, np.array([6.0])))
        add("個別テスト", "_calcLipschitz", "固有値と行列・ベクトル", identity, "dfd._calcLipschitz(identity,2)", lambda: dfd._calcLipschitz(identity, 2), (2.0, identity, np.ones(1), 1.0))
        def check_fista(result):
            finite_tuple(result, 4)
            compare(result[0], image)
            compare(result[1], 3)
            compare(result[3], image)
            assert isinstance(result[2], float) and result[2] > 1
        add("個別テスト", "_FISTA", "反復回数・加速係数・画像", image, "dfd._FISTA(image,image,identity,2.0,2,1.5)", lambda: dfd._FISTA(image, image, identity, 2.0, 2, 1.5), "4要素tuple、画像は入力同一、次回回数3、t>1", check_fista)
        add("個別テスト", "_optimizeAIFImage", "更新画像と補助出力", image, "dfd._optimizeAIFImage(identity,stack,image,2)", lambda: dfd._optimizeAIFImage(identity, stack, image, 2), (image, 2, image, image, image))
        # [統合テスト 1〜2] 主処理まで実際の補助関数を接続する。
        add("統合テスト", "_alternatingMinimization", "交互最適化全戻り値", image, "dfd._alternatingMinimization(image,stack)", lambda: dfd._alternatingMinimization(image, stack), (np.array([[0.13819660112501053]]), image, np.array([[2.0], [6.0]]), np.array([[2.0], [6.0]]), 0.0, identity))
        add("統合テスト", "depthFromDefocus", "主処理とTensor3の返却", images, "dfd.depthFromDefocus(stack)", lambda: dfd.depthFromDefocus(stack), (np.array([[0.13819660112501053]]), image))
        # [個別テスト 21〜22] 実ファイルを読み、軸順・辞書順・各パラメータを確認する。
        rgb = np.array([[[1, 2, 3], [4, 5, 6]]], dtype=np.uint8)
        Image.fromarray(rgb + 6).save(path / "2.png")
        Image.fromarray(rgb).save(path / "10.PNG")
        expected_images = np.array([[[[1., 4.]], [[2., 5.]], [[3., 6.]]], [[[7., 10.]], [[8., 11.]], [[9., 12.]]]])
        add("個別テスト", "Input.loadImagesFromDirectory", "画像とファイル名", str(path), "dfd.Input.loadImagesFromDirectory(directoryPath,'png')", lambda: dfd.Input.loadImagesFromDirectory(str(path), "png"), (expected_images, ["10.PNG", "2.png"]))
        params = {"focalLength": 0.05, "focusDistance": [2, 1], "apertureDiameter": 0.01, "pixelSize": 1.0}
        (path / "params.json").write_text(json.dumps(params))
        add("個別テスト", "Input.loadOpticalParametersFromDirectory", "JSONと配列順", params, "dfd.Input.loadOpticalParametersFromDirectory(directoryPath)", lambda: dfd.Input.loadOpticalParametersFromDirectory(str(path)), (0.05, np.array([2.0, 1.0]), 0.01, 1.0))
        # [統合テスト 3] 仮想画像生成をそのまま呼ぶ。
        add("統合テスト", "Input.makeVirtualFocalStackImages", "生成画像と4つの次元数", image, "dfd.Input.makeVirtualFocalStackImages(image,identity,0.05,[1,2],0.01,1.0,3)", lambda: dfd.Input.makeVirtualFocalStackImages(image, identity, 0.05, np.array([1.0, 2.0]), 0.01, 1.0, 3), (np.concatenate([images, images]), 2, 2, 1, 1))
        # [統合テスト 4〜6] C/F配置と非連続スライスでもTensorの全要素と軸順を保持する。
        axis_expected = np.arange(8, dtype=np.float64).reshape(2, 2, 1, 2)
        for name, source in [("C配置", axis_expected.copy(order="C")), ("F配置", axis_expected.copy(order="F")), ("非連続", np.arange(16, dtype=np.float64).reshape(2, 2, 1, 4)[..., ::2] / 2)]:
            if name == "非連続":
                # 算術演算後に連続化されないよう、スライスした配列を直接入力する。
                backing = np.repeat(axis_expected, 2, axis=3)
                source = backing[..., ::2]
                assert not source.flags.c_contiguous and not source.flags.f_contiguous
            def check_stack(source=source):
                actual = dfd.FocalStack(source, 0.05, [1.0, 2.0], 0.01, 1.0)
                compare(actual.img, axis_expected)
                compare(actual.allImg, np.array([[0., 1., 4., 5.], [2., 3., 6., 7.]]))
                compare(actual.makeAllImage(), np.array([[0., 1., 4., 5.], [2., 3., 6., 7.]]))
                compare(actual.getFlattenedImage(1), np.array([[4., 5.], [6., 7.]]))
                compare(actual.focusDistance, np.array([1., 2.]))
                assert actual.focalLength == 0.05 and actual.apertureDiameter == 0.01 and actual.pixelSize == 1.0
                assert actual.imageHeight == 1 and actual.imageWidth == 2
                return actual.img
            add("統合テスト", "FocalStack・makeAllImage・getFlattenedImage", name + "の軸順保持", source, "FocalStack(source,...); .img; .makeAllImage(); .getFlattenedImage(1)", check_stack, axis_expected)
        # [異常系テスト 1〜3] pybind11の型・次元検証と既存I/O例外を実関数で確認する。
        add("異常系テスト", "_makeGaussianWeight", "引数の型違反", "wrong", "dfd._makeGaussianWeight('wrong')", lambda: dfd._makeGaussianWeight("wrong"), error=TypeError)
        add("異常系テスト", "_calcPixelGradientStrength", "Tensor次元数違反", identity, "dfd._calcPixelGradientStrength(identity)", lambda: dfd._calcPixelGradientStrength(identity), error=TypeError)
        add("異常系テスト", "Input.loadOpticalParametersFromDirectory", "ファイルなし", str(path / "missing"), "dfd.Input.loadOpticalParametersFromDirectory(missing)", lambda: dfd.Input.loadOpticalParametersFromDirectory(str(path / "missing")), error=RuntimeError)
        for category, number, target, name, inputs, code, execute, expected, validate, error in cases:
            print(f"\n[{category} {number}] {name}\n対象関数: {target}\n概要: {name}\n入力: {inputs}\n実行したコード: {code}\n期待条件: 公開契約・型・shape・固定値または不変条件、rtol=0・atol=1e-4\n期待出力: {error.__name__ if error else expected}", flush=True)
            try:
                if error:
                    try:
                        actual = execute()
                    except error as exception:
                        actual = f"{type(exception).__name__}: {exception}"
                        if target == "Input.loadOpticalParametersFromDirectory":
                            assert str(exception) == "光学パラメータファイルを読み込めません: " + str(path / "missing/params.json")
                    else:
                        raise AssertionError("期待した例外なし")
                else:
                    actual = execute()
                    if validate:
                        validate(actual)
                    else:
                        compare(actual, expected)
                print(f"実際の出力: {actual}\n期待出力との比較: 一致\n[{category} {number}] 合格", flush=True)
                counts[category] += 1
            except Exception as exception:
                print(f"実際の出力: {locals().get('actual', '未取得')}\n原因: {exception}\n期待出力との比較: 不一致\n[{category} {number}] 不合格", flush=True)
                summary(counts, totals)
                return 1
    summary(counts, totals)
    return 0


def summary(counts, totals):
    for kind in counts:
        print(f"{kind}: {counts[kind]}/{totals[kind]}件合格")
    print(f"全体: {sum(counts.values())}/{sum(totals.values())}件合格")


if __name__ == "__main__":
    raise SystemExit(main())
