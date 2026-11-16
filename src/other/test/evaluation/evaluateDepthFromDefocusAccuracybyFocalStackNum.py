"""枚数別評価の実コードを、ファイル書き込み・モックなしで検証する。"""

import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import evaluateDepthFromDefocusAccuracybyFocalStackNum as evaluation
from src.modules.depthFromDefocus import FocalStack, depthFromDefocus


def describeStack(stack):
    """表示・比較のために実際のスタックの属性を取り出す。値は変更しない。"""
    return {name: getattr(stack, name) for name in (
        "img", "focusDistance", "focalLength", "apertureDiameter", "pixelSize",
    )}


def compare(actual, expected):
    """型・shapeを確認してから値を比較する。比較前の丸めは行わない。"""
    if isinstance(expected, np.ndarray):
        assert isinstance(actual, np.ndarray)
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-4)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for name in expected:
            compare(actual[name], expected[name])
    elif isinstance(expected, (list, tuple)):
        assert type(actual) is type(expected)
        assert len(actual) == len(expected)
        for value, reference in zip(actual, expected):
            compare(value, reference)
    else:
        assert actual == expected


def checkEstimates(stack, outputDirectory):
    """実推定と条件反復を検証する。トレースは入力の読み取りだけに使用する。"""
    before = {name: value.copy() if isinstance(value, np.ndarray) else value
              for name, value in describeStack(stack).items()}
    calls = []

    def trace(frame, event, arg):
        if event == "call" and frame.f_code is depthFromDefocus.__code__:
            selected = frame.f_locals["focalStack"]
            calls.append(describeStack(selected))
        return trace

    # 呼び出しを観察するだけで、引数・戻り値・実装を差し替えない。
    previousTrace = sys.gettrace()
    try:
        sys.settrace(trace)
        results = list(evaluation.iterEstimates(stack, outputDirectory))
    finally:
        sys.settrace(previousTrace)

    N, C, H, W = stack.img.shape
    assert len(results) == len(calls) == N - 1
    for index, (K, depthMap, AIFImage, depthPath, imagePath) in enumerate(results):
        assert K == index + 2
        # 期待する先頭K要素と実際の主関数入力を全要素比較する。
        expectedStack = dict(before, img=before["img"][:K], focusDistance=before["focusDistance"][:K])
        compare(calls[index], expectedStack)
        assert depthMap.shape == (H, W) and np.issubdtype(depthMap.dtype, np.floating)
        assert AIFImage.shape == (C, H, W) and np.issubdtype(AIFImage.dtype, np.floating)
        assert np.all(np.isfinite(depthMap)) and np.all((depthMap >= 0.1) & (depthMap <= 10.0))
        assert np.all(np.isfinite(AIFImage)) and np.all((AIFImage >= 0) & (AIFImage <= 255))
        assert depthPath == outputDirectory / f"depthMap_K{K:04d}.csv"
        assert imagePath == outputDirectory / f"AIFImage_K{K:04d}.png"
        print(f"実推定 K={K}: depthMap={depthMap!r}, AIFImage={AIFImage!r}")
    compare(describeStack(stack), before)
    return {"Kの順序": [result[0] for result in results], "実呼び出し回数": len(calls),
            "先頭K要素との対応": True, "型・shape・値域": True, "元入力の保持": True}


def main():
    # 全入力は実行前に用意する。ファイル・ディレクトリの生成は行わない。
    params = {"focalLength": 0.05, "focusDistance": [1.0, 2.0, 3.0],
              "apertureDiameter": 0.01, "pixelSize": 1.0}
    images = np.array([[[[1, 21, 41], [2, 22, 42]]],
                       [[[3, 23, 43], [4, 24, 44]]],
                       [[[5, 25, 45], [6, 26, 46]]]], dtype=float)
    expectedImg = np.array([[[[1, 2]], [[21, 22]], [[41, 42]]],
                            [[[3, 4]], [[23, 24]], [[43, 44]]],
                            [[[5, 6]], [[25, 26]], [[45, 46]]]], dtype=float)
    fullStack = evaluation.makeFullFocalStack(images, params)
    inputDirectory, outputDirectory = evaluation.getEvaluationPaths()
    cases = []

    def add(kind, name, target, inputs, code, run, expected, exception=None):
        number = sum(case["kind"] == kind for case in cases) + 1
        cases.append(dict(kind=kind, number=number, name=name, target=target, inputs=inputs,
                          code=code, run=run, expected=expected, exception=exception))

    # [個別テスト 1] パス生成。ディレクトリ作成は呼び出さない。
    add("個別テスト", "固定データセットの入力・出力パス", "getEvaluationPaths", "引数なし",
        "getEvaluationPaths()", evaluation.getEvaluationPaths,
        (PROJECT_ROOT / "data/inputs/focalStacks" / evaluation.DATASET_NAME,
         PROJECT_ROOT / "data/outputs/evaluation/evaluateDepthFromDefocusAccuracybyFocalStackNum" / evaluation.DATASET_NAME))

    # [個別テスト 2] ファイル名を番号順に並べ、params.jsonを除外する。
    names = ["IMG_0003.jpg", "params.json", "IMG_0001.jpg", "IMG_0002.jpg"]
    add("個別テスト", "画像名の連番検証と整列", "validateImageFileNames", names,
        "validateImageFileNames(names)", lambda: evaluation.validateImageFileNames(names),
        ["IMG_0001.jpg", "IMG_0002.jpg", "IMG_0003.jpg"])

    # [個別テスト 3] 非正方形画像の全画素を、独立に記述した期待配列と比較する。
    expectedStack = dict(params, img=expectedImg, focusDistance=np.array([1, 2, 3], dtype=float))
    add("個別テスト", "NHWCからNCHWへの軸順変換と光学値", "makeFullFocalStack",
        {"images": images, "params": params}, "makeFullFocalStack(images, params)",
        lambda: describeStack(evaluation.makeFullFocalStack(images, params)), expectedStack)

    # [個別テスト 4] 画像・合焦距離の先頭K要素が対応するか確認する。
    add("個別テスト", "先頭2枚と対応する合焦距離の取得", "selectFocalStack",
        {"fullFocalStack": describeStack(fullStack), "K": 2}, "selectFocalStack(fullStack, 2)",
        lambda: describeStack(evaluation.selectFocalStack(fullStack, 2)),
        dict(expectedStack, img=expectedImg[:2], focusDistance=np.array([1, 2], dtype=float)))

    # [個別テスト 5] 選択前後の元配列の保持と、メモリ非共有を確認する。
    def checkSelection():
        selected = evaluation.selectFocalStack(fullStack, 3)
        compare(describeStack(fullStack), expectedStack)
        return {"新しいインスタンス": selected is not fullStack,
                "画像メモリ非共有": not np.shares_memory(selected.img, fullStack.img),
                "合焦距離メモリ非共有": not np.shares_memory(selected.focusDistance, fullStack.focusDistance)}

    add("個別テスト", "全枚数の選択でも元スタックを変更しない", "selectFocalStack",
        {"fullFocalStack": describeStack(fullStack), "K": 3}, "selectFocalStack(fullStack, 3)",
        checkSelection, {"新しいインスタンス": True, "画像メモリ非共有": True, "合焦距離メモリ非共有": True})

    # [個別テスト 6] 保存予定パスだけを比較し、保存しない。
    add("個別テスト", "K付きの保存予定ファイル名", "getOutputPaths", {"outputDirectory": outputDirectory, "K": 2},
        "getOutputPaths(outputDirectory, 2)", lambda: evaluation.getOutputPaths(outputDirectory, 2),
        (outputDirectory / "depthMap_K0002.csv", outputDirectory / "AIFImage_K0002.png"))

    # [個別テスト 7] RGBの位置対応、上下限と小数切り捨てを既知配列で検証する。
    aif = np.array([[[0, 255]], [[123.9, 1.9]], [[42.5, 254.9]]], dtype=float)
    add("個別テスト", "PNG用配列の軸順・RGB・uint8変換", "preparePNGImage", aif,
        "preparePNGImage(aif)", lambda: evaluation.preparePNGImage(aif),
        np.array([[[0, 123, 42], [255, 1, 254]]], dtype=np.uint8))

    # [統合テスト 1] 非正方形の実スタックを実推定へ渡し、戻り値契約を確認する。
    pairImages = np.array([[[[1, 21, 41], [2, 22, 42]]],
                           [[[1.1, 21.1, 41.1], [2.1, 22.1, 42.1]]]], dtype=float)
    pairParams = dict(params, focusDistance=[1.0, 2.0])
    pairStack = evaluation.makeFullFocalStack(pairImages, pairParams)
    add("統合テスト", "非正方形画像での実推定と保存予定の対応", "iterEstimates",
        {"fullFocalStack": describeStack(pairStack), "outputDirectory": outputDirectory},
        "list(iterEstimates(pairStack, outputDirectory))", lambda: checkEstimates(pairStack, outputDirectory),
        {"Kの順序": [2], "実呼び出し回数": 1, "先頭K要素との対応": True, "型・shape・値域": True, "元入力の保持": True})

    # [統合テスト 2] 2枚、3枚と増やし、実際の主関数入力とN-1回の呼び出しを確認する。
    threeImages = np.array([[[[1, 21, 41]]], [[[1.05, 21.05, 41.05]]],
                            [[[1.1, 21.1, 41.1]]]], dtype=float)
    threeStack = evaluation.makeFullFocalStack(threeImages, params)
    add("統合テスト", "K=2からNまでの実推定の反復", "iterEstimates",
        {"fullFocalStack": describeStack(threeStack), "outputDirectory": outputDirectory},
        "list(iterEstimates(threeStack, outputDirectory))", lambda: checkEstimates(threeStack, outputDirectory),
        {"Kの順序": [2, 3], "実呼び出し回数": 2, "先頭K要素との対応": True, "型・shape・値域": True, "元入力の保持": True})

    # [異常系テスト 1〜8] 名前の型、命名規則、連番、追加ファイル、枚数を1条件ずつ不正にする。
    for name, invalid, exception, message in [
        ("None", None, TypeError, "ファイル名は文字列のリストで指定してください"),
        ("型違反", "IMG_0001.jpg", TypeError, "ファイル名は文字列のリストで指定してください"),
        ("要素型違反", [1, "IMG_0002.jpg"], TypeError, "ファイル名は文字列のリストで指定してください"),
        ("命名規則違反", ["IMG_0001.jpg", "IMG_002.jpg"], ValueError, "命名規則外のファイルがあります: IMG_002.jpg"),
        ("欠番", ["IMG_0001.jpg", "IMG_0003.jpg"], ValueError, "画像名はIMG_0001.jpgからの欠番・重複のない連番にしてください"),
        ("追加ファイル", ["IMG_0001.jpg", "IMG_0002.jpg", "note.txt"], ValueError, "命名規則外のファイルがあります: note.txt"),
        ("2枚未満", ["IMG_0001.jpg"], ValueError, "焦点スタック画像は2枚以上必要です"),
        ("重複", ["IMG_0001.jpg", "IMG_0001.jpg"], ValueError, "画像名はIMG_0001.jpgからの欠番・重複のない連番にしてください"),
    ]:
        add("異常系テスト", f"ファイル名の{name}", "validateImageFileNames", invalid,
            "validateImageFileNames(invalid)", lambda invalid=invalid: evaluation.validateImageFileNames(invalid), message, exception)

    # [異常系テスト 9〜] 画像とJSONパラメータを1条件ずつ不正にし、実入力検証へ渡す。
    imageErrors = [
        ("None", None, TypeError, "imagesはNumPy配列にしてください"),
        ("型違反", [], TypeError, "imagesはNumPy配列にしてください"),
        ("要素型", images.astype(str), TypeError, "imagesの要素は実数にしてください"),
        ("次元", images[0], ValueError, "imagesのshapeは(N, H, W, 3)にしてください"),
        ("チャネル数", images[..., :2], ValueError, "imagesのshapeは(N, H, W, 3)にしてください"),
        ("枚数", images[:1], ValueError, "画像は2枚以上、高さ・幅は1以上にしてください"),
        ("空の高さ", images[:, :0], ValueError, "画像は2枚以上、高さ・幅は1以上にしてください"),
        ("空の幅", images[:, :, :0], ValueError, "画像は2枚以上、高さ・幅は1以上にしてください"),
    ]
    for value, label in [(-1.0, "負値"), (256.0, "255超過"), (np.nan, "NaN"), (np.inf, "無限大")]:
        invalid = images.copy()
        invalid[0, 0, 0, 0] = value
        imageErrors.append((label, invalid, ValueError, "画像値は有限かつ0以上255以下にしてください"))
    for name, invalid, exception, message in imageErrors:
        add("異常系テスト", f"画像の{name}", "makeFullFocalStack", {"images": invalid, "params": params},
            "makeFullFocalStack(invalid, params)", lambda invalid=invalid: evaluation.makeFullFocalStack(invalid, params), message, exception)

    parameterErrors = [("None", None, TypeError, "paramsは辞書にしてください"),
                       ("型違反", [], TypeError, "paramsは辞書にしてください")]
    for key in params:
        invalid = dict(params)
        del invalid[key]
        parameterErrors.append((f"{key}欠落", invalid, ValueError, f"paramsに{key}がありません"))
    for key in ("focalLength", "apertureDiameter", "pixelSize"):
        for value, exception, message in [
            (None, TypeError, f"{key}はfloatにしてください"),
            (1, TypeError, f"{key}はfloatにしてください"),
            (0.0, ValueError, f"{key}は有限かつ0より大きい値にしてください"),
            (float("nan"), ValueError, f"{key}は有限かつ0より大きい値にしてください"),
            (float("inf"), ValueError, f"{key}は有限かつ0より大きい値にしてください"),
        ]:
            parameterErrors.append((f"{key}={value}", dict(params, **{key: value}), exception, message))
    for value, exception, message in [
        (None, TypeError, "focusDistanceの要素は実数にしてください"),
        (["a", "b", "c"], TypeError, "focusDistanceの要素は実数にしてください"),
        ([1.0, 2.0], ValueError, "focusDistanceは画像枚数と同じ長さの1次元配列にしてください"),
        ([[1.0], [2.0], [3.0]], ValueError, "focusDistanceは画像枚数と同じ長さの1次元配列にしてください"),
        ([[1.0], 2.0, 3.0], ValueError, "focusDistanceは画像枚数と同じ長さの1次元配列にしてください"),
        ([0.0, 2.0, 3.0], ValueError, "focusDistanceは有限かつ0より大きい値にしてください"),
        ([float("nan"), 2.0, 3.0], ValueError, "focusDistanceは有限かつ0より大きい値にしてください"),
        ([float("inf"), 2.0, 3.0], ValueError, "focusDistanceは有限かつ0より大きい値にしてください"),
    ]:
        parameterErrors.append((f"focusDistance={value}", dict(params, focusDistance=value), exception, message))
    for name, invalid, exception, message in parameterErrors:
        add("異常系テスト", name, "makeFullFocalStack", {"images": images, "params": invalid},
            "makeFullFocalStack(images, invalid)", lambda invalid=invalid: evaluation.makeFullFocalStack(images, invalid), message, exception)

    # 選択するKの型・範囲だけを不正にする。後続の推定は呼び出されない。
    for invalid in (None, "2", True, 1, 4):
        exception = TypeError if type(invalid) is not int else ValueError
        message = "Kはintにしてください" if exception is TypeError else "Kは2以上、全画像枚数以下にしてください"
        add("異常系テスト", f"K={invalid}", "selectFocalStack", {"K": invalid, "stack": describeStack(fullStack)},
            "selectFocalStack(fullStack, invalid)", lambda invalid=invalid: evaluation.selectFocalStack(fullStack, invalid), message, exception)

    # PNG変換への不正な型・shape・数値条件を、保存せず確認する。
    pngErrors = [(None, TypeError, "AIFImageはfloat要素のNumPy配列にしてください"),
                 (aif.astype(int), TypeError, "AIFImageはfloat要素のNumPy配列にしてください"),
                 (aif[0], ValueError, "AIFImageのshapeは(3, H, W)、高さ・幅は1以上にしてください"),
                 (aif[:2], ValueError, "AIFImageのshapeは(3, H, W)、高さ・幅は1以上にしてください"),
                 (aif[:, :0], ValueError, "AIFImageのshapeは(3, H, W)、高さ・幅は1以上にしてください"),
                 (aif[:, :, :0], ValueError, "AIFImageのshapeは(3, H, W)、高さ・幅は1以上にしてください")]
    for value in (-1.0, 256.0, np.nan, np.inf):
        invalid = aif.copy()
        invalid[0, 0, 0] = value
        pngErrors.append((invalid, ValueError, "AIFImageは有限かつ0以上255以下にしてください"))
    for invalid, exception, message in pngErrors:
        add("異常系テスト", "PNG変換の入力検証", "preparePNGImage", invalid,
            "preparePNGImage(invalid)", lambda invalid=invalid: evaluation.preparePNGImage(invalid), message, exception)

    # [個別テスト 8] 承認された大文字拡張子を維持し、混在時も番号で整列する。
    mixedNames = ["IMG_0003.JPG", "IMG_0001.JPG", "IMG_0002.jpg", "params.json"]
    add("個別テスト", "大文字JPGと小文字jpgの混在", "validateImageFileNames", mixedNames,
        "validateImageFileNames(mixedNames)", lambda: evaluation.validateImageFileNames(mixedNames),
        ["IMG_0001.JPG", "IMG_0002.jpg", "IMG_0003.JPG"])

    # 拡張子だけが違う同じ画像番号を、実際の入力検証へ渡す。
    duplicateNames = ["IMG_0001.jpg", "IMG_0001.JPG", "IMG_0002.jpg"]
    add("異常系テスト", "拡張子が異なる同じ番号の重複", "validateImageFileNames", duplicateNames,
        "validateImageFileNames(duplicateNames)", lambda: evaluation.validateImageFileNames(duplicateNames),
        "画像名はIMG_0001.jpgからの欠番・重複のない連番にしてください", ValueError)

    # 型違反・Noneは各公開処理の入口に直接入力する。
    for invalid in (None, []):
        add("異常系テスト", "選択元の型違反", "selectFocalStack", {"fullFocalStack": invalid, "K": 2},
            "selectFocalStack(invalid, 2)", lambda invalid=invalid: evaluation.selectFocalStack(invalid, 2),
            "fullFocalStackはFocalStackにしてください", TypeError)
        add("異常系テスト", "反復入力の型違反", "iterEstimates", {"fullFocalStack": invalid, "outputDirectory": outputDirectory},
            "list(iterEstimates(invalid, outputDirectory))",
            lambda invalid=invalid: list(evaluation.iterEstimates(invalid, outputDirectory)),
            "fullFocalStackはFocalStackにしてください", TypeError)
    for invalid in (None, "2", 1):
        add("異常系テスト", "出力パスのK条件違反", "getOutputPaths", {"K": invalid, "outputDirectory": outputDirectory},
            "getOutputPaths(outputDirectory, invalid)", lambda invalid=invalid: evaluation.getOutputPaths(outputDirectory, invalid),
            "Kはintにしてください" if type(invalid) is not int else "Kは2以上にしてください",
            TypeError if type(invalid) is not int else ValueError)
    singleStack = FocalStack(expectedImg[:1].copy(), 0.05, np.array([1.0]), 0.01, 1.0)
    add("異常系テスト", "反復元の2枚未満", "iterEstimates", describeStack(singleStack),
        "list(iterEstimates(singleStack, outputDirectory))",
        lambda: list(evaluation.iterEstimates(singleStack, outputDirectory)),
        "焦点スタック画像は2枚以上必要です", ValueError)

    # 例外発生後に次のKへ進まないことを、実入力検証と読取専用トレースで確認する。
    def checkStop():
        invalidStack = evaluation.makeFullFocalStack(images, params)
        invalidStack.img[0, 0, 0, 0] = -1.0
        selectedCounts = []

        def trace(frame, event, arg):
            if event == "call" and frame.f_code is evaluation.selectFocalStack.__code__:
                selectedCounts.append(frame.f_locals["K"])
            return trace

        previousTrace = sys.gettrace()
        try:
            sys.settrace(trace)
            try:
                list(evaluation.iterEstimates(invalidStack, outputDirectory))
            except ValueError as error:
                message = str(error)
            else:
                raise AssertionError("期待するValueErrorが発生しませんでした")
        finally:
            sys.settrace(previousTrace)
        return {"選択したK": selectedCounts, "例外": message}

    add("異常系テスト", "実エラー時に後続Kへ進まない", "iterEstimates",
        {"画像": images, "不正項目": "第1画像の[0,0,0]のみ-1.0", "params": params},
        "list(iterEstimates(invalidStack, outputDirectory))", checkStop,
        {"選択したK": [2], "例外": "img values must be between 0 and 255"})

    # パスのNoneと代表的な不適切な型を、I/O開始前の検証へ直接渡す。
    for invalid in (None, "path"):
        add("異常系テスト", "画像入力パスの型違反", "loadImages", {"inputDirectory": invalid, "names": names},
            "loadImages(invalid, names)", lambda invalid=invalid: evaluation.loadImages(invalid, names),
            "inputDirectoryはPathにしてください", TypeError)
        add("異常系テスト", "JSON入力パスの型違反", "loadParameters", invalid,
            "loadParameters(invalid)", lambda invalid=invalid: evaluation.loadParameters(invalid),
            "paramsPathはPathにしてください", TypeError)
        add("異常系テスト", "保存予定パスの型違反", "getOutputPaths", {"outputDirectory": invalid, "K": 2},
            "getOutputPaths(invalid, 2)", lambda invalid=invalid: evaluation.getOutputPaths(invalid, 2),
            "outputDirectoryはPathにしてください", TypeError)
        add("異常系テスト", "反復出力パスの型違反", "iterEstimates", {"outputDirectory": invalid, "stack": describeStack(fullStack)},
            "list(iterEstimates(fullStack, invalid))", lambda invalid=invalid: list(evaluation.iterEstimates(fullStack, invalid)),
            "outputDirectoryはPathにしてください", TypeError)

    # 既存データだけを読み取る。入力規則不一致は配列テストと区別する。
    imageReadReason = "指定データセットが存在しません"
    if inputDirectory.is_dir():
        try:
            existingNames = evaluation.validateImageFileNames([entry.name for entry in inputDirectory.iterdir()])
        except ValueError as error:
            imageReadReason = str(error)
        else:
            imageReadReason = None
            with Image.open(inputDirectory / existingNames[0]) as reference:
                expectedShape = (len(existingNames), reference.height, reference.width, 3)

            def checkExistingImages():
                # 本体の読込結果を、各元ファイルのRGB画素と全要素比較する。
                actual = evaluation.loadImages(inputDirectory, existingNames)
                for index, name in enumerate(existingNames):
                    with Image.open(inputDirectory / name) as reference:
                        np.testing.assert_array_equal(actual[index], np.asarray(reference.convert("RGB")))
                return {"shape": actual.shape, "dtype": str(actual.dtype), "全画素のRGB・番号順対応": True}

            add("個別テスト", "既存JPEGのRGB読み込み", "loadImages", {"inputDirectory": inputDirectory, "names": existingNames},
                "loadImages(inputDirectory, existingNames)", checkExistingImages,
                {"shape": expectedShape, "dtype": "uint8", "全画素のRGB・番号順対応": True})
        if (inputDirectory / "params.json").is_file():
            expectedParams = json.loads((inputDirectory / "params.json").read_text(encoding="utf-8"))
            add("個別テスト", "既存JSONの辞書読み込み", "loadParameters", inputDirectory / "params.json",
                "loadParameters(inputDirectory / 'params.json')",
                lambda: evaluation.loadParameters(inputDirectory / "params.json"), expectedParams)

    kinds = ("個別テスト", "統合テスト", "異常系テスト")
    cases.sort(key=lambda case: kinds.index(case["kind"]))
    totals = {kind: sum(case["kind"] == kind for case in cases)
              for kind in ("個別テスト", "統合テスト", "異常系テスト")}
    passed = dict.fromkeys(totals, 0)
    for case in cases:
        label = f"[{case['kind']} {case['number']}]"
        print(f"\n{label} {case['name']}\n対象関数: {case['target']}\n概要: {case['name']}")
        print(f"入力: {case['inputs']!r}\n実行したコード: {case['code']}")
        expected = case["expected"]
        exception = case["exception"]
        print(f"期待条件: {'例外型・日本語メッセージの完全一致' if exception else '型・shape・値の一致。数値比較はrtol=0、atol=1e-4'}")
        print(f"期待出力: {exception.__name__ + ': ' if exception else ''}{expected!r}")
        try:
            try:
                actual = case["run"]()
            except Exception as error:
                print(f"実際の出力: {type(error).__name__}: {str(error)!r}")
                if exception is None:
                    raise
                assert type(error) is exception
                assert str(error) == expected
            else:
                print(f"実際の出力: {actual!r}")
                assert exception is None, "期待する例外が発生しませんでした"
                compare(actual, expected)
        except Exception:
            print("期待出力との比較: 不一致\n結果: 不合格。後続テストは未実行")
            for kind in totals:
                print(f"{kind}: {passed[kind]}/{totals[kind]}件合格")
            raise
        passed[case["kind"]] += 1
        print("期待出力との比較: 一致\n結果: 合格")

    print("\nテスト結果: 合格")
    for kind in totals:
        print(f"{kind}: {passed[kind]}/{totals[kind]}件合格")
    print(f"全体: {sum(passed.values())}/{len(cases)}件合格")
    if imageReadReason is not None:
        print(f"未検証: JPEGのRGB読み込み。理由: {imageReadReason}")
    if not (inputDirectory / "params.json").is_file():
        print("未検証: params.jsonが存在しないため、JSONファイルの読み込み")
    print("未検証: 出力先作成、CSV・PNG保存・上書き、保存を含むスクリプト全体の実行")
    print("未検証: 正解深度との比較・数値的な推定精度（今回の範囲外）")
    print("結果ログは仕様に従いファイル保存しません")


if __name__ == "__main__":
    main()
