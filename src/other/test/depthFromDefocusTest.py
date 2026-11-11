import sys
from pathlib import Path
from pprint import pformat

import numpy as np

# ファイルを直接実行した場合も、プロジェクトの実装をimportできるようにする。
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.modules.depthFromDefocus import (
    FocalStack,
    alternatingMinimization,
    depthFromDefocus,
    initAIFImage,
)


if __name__ == "__main__":
    TEST_TARGET = "Depth from Defocus"

    # 条件が偽の場合にテストを不合格として停止する共通確認関数。
    def require(condition, message):
        if not condition:
            raise AssertionError(message)

    # 各テストの説明と結果を同じ形式で表示し、不合格時は例外を再送出して後続テストを停止する。
    def runTestCase(
        category,
        number,
        targetFunction,
        name,
        overview,
        testInput,
        executionCode,
        goal,
        expectedOutput,
        testFunction,
    ):
        executedTestCounts[category] += 1
        displayedNumber = executedTestCounts[category]
        print(f"\n[{category} {displayedNumber}] {name}")
        print(f"対象関数 : {targetFunction}")
        print(f"概要     : {overview}")
        print(f"入力     : {testInput}")
        print(f"実行コード: {executionCode}")
        print(f"期待条件 : {goal}")
        print(f"期待出力 : {pformat(expectedOutput, sort_dicts=False)}")
        try:
            actualOutput = testFunction()
        except Exception as error:
            print(f"実際の出力: {type(error).__name__}: {error}")
            print("結果     : 不合格")
            raise
        print(f"実際の出力: {pformat(actualOutput, sort_dicts=False)}")
        if isinstance(expectedOutput, dict) and isinstance(expectedOutput.get("depthMap"), str):
            # 全画素の深度は表示を保持し、真値の代わりに探索範囲の不変条件で検証する。
            values = np.asarray(actualOutput["depthMap"])
            matches = np.all(np.isfinite(values)) and np.all((0.1 <= values) & (values <= 10.0))
            images = np.asarray(actualOutput["AIFImage"])
            matches = matches and np.all(np.isfinite(images)) and np.all((0. <= images) & (images <= 255.))
            matches = matches and all(actualOutput[key] == value for key, value in expectedOutput.items()
                                      if key not in ("depthMap", "AIFImage"))
        else:
            matches = actualOutput == expectedOutput
        if not matches:
            print("出力比較 : 不一致")
            print("結果     : 不合格")
            raise AssertionError("実際の出力が期待出力と一致しません")
        print("出力比較 : 一致")
        print("結果     : 合格")

    # 正常系テストで全関数へ渡す、数値条件も満たしたFocalStack。
    validFocalStack = FocalStack(
        img=np.array(
            [
                [
                    [[10.0, 40.0], [70.0, 100.0]],
                    [[20.0, 50.0], [80.0, 110.0]],
                    [[30.0, 60.0], [90.0, 120.0]],
                ],
                [
                    [[20.0, 50.0], [80.0, 110.0]],
                    [[30.0, 60.0], [90.0, 120.0]],
                    [[40.0, 70.0], [100.0, 130.0]],
                ],
            ]
        ),
        focalLength=0.05,
        focusDistance=np.array([1.0, 2.0]),
        apertureDiameter=0.01,
        pixelSize=0.000005,
    )

    # FocalStackへ実際に渡す全引数を生成し、各テストの入力と実行内容を一致させる。
    def createFocalStackArguments(replacements=None):
        arguments = {
            "img": validFocalStack.img.copy(),
            "focalLength": validFocalStack.focalLength,
            "focusDistance": validFocalStack.focusDistance.copy(),
            "apertureDiameter": validFocalStack.apertureDiameter,
            "pixelSize": validFocalStack.pixelSize,
        }
        if replacements is not None:
            arguments.update(replacements)
        return arguments

    # ndarrayは型、shape、要素型、全要素を示し、入力内容を省略せず表示する。
    def formatInputValues(arguments):
        formattedArguments = {}
        for argumentName, value in arguments.items():
            if isinstance(value, np.ndarray):
                formattedArguments[argumentName] = {
                    "型": "ndarray",
                    "shape": value.shape,
                    "要素の型": str(value.dtype),
                    "値": value.tolist(),
                }
            else:
                formattedArguments[argumentName] = {
                    "型": type(value).__name__,
                    "値": value,
                }
        return pformat(formattedArguments, sort_dicts=False)

    testCounts = {
        "個別テスト": 0,
        "統合テスト": 0,
        "異常系テスト": 0,
    }
    executedTestCounts = {
        "個別テスト": 0,
        "統合テスト": 0,
        "異常系テスト": 0,
    }
    print("=" * 40)
    print(f"{TEST_TARGET} テスト")
    print("=" * 40)

    # 個別テスト1: initAIFImageの出力契約
    def testInitAIFImage():
        # 実関数を実行し、画像を表す3次元配列が返ることを確認する。
        output = initAIFImage(validFocalStack)
        require(isinstance(output, np.ndarray), "出力はnp.ndarrayである必要があります")
        require(output.ndim == 3, "出力は3次元である必要があります")
        require(output.size > 0, "出力は空でない必要があります")
        # ターミナル表示用に、実際の型とshapeを返す。
        return {"型": type(output).__name__, "shape": output.shape}

    testCounts["個別テスト"] += 1
    runTestCase(
        "個別テスト",
        testCounts["個別テスト"],
        "initAIFImage",
        "initAIFImageの出力契約",
        "初期AIF画像の型と次元を確認します。",
        "FocalStackのインスタンス",
        "output = initAIFImage(validFocalStack)",
        "3次元のnp.ndarrayを返す",
        {"型": "ndarray", "shape": (3, 2, 2)},
        testInitAIFImage,
    )

    # 個別テスト2: alternatingMinimizationの出力契約
    def testAlternatingMinimization():
        # 初期AIF画像として、仕様上必要な3次元配列を用意する。
        initialAIFImage = np.array(
            [
                [[15.0, 45.0], [75.0, 105.0]],
                [[25.0, 55.0], [85.0, 115.0]],
                [[35.0, 65.0], [95.0, 125.0]],
            ]
        )
        # 実関数の深度更新とAIF最適化を接続し、深度マップとAIF画像を取得する。
        depthMap, AIFImage = alternatingMinimization(
            initialAIFImage,
            validFocalStack,
        )
        # 深度マップは各画素位置を保持する2次元配列であることを確認する。
        require(isinstance(depthMap, np.ndarray), "depthMapはnp.ndarrayである必要があります")
        require(depthMap.ndim == 2, "depthMapは2次元である必要があります")
        require(depthMap.size > 0, "depthMapは空でない必要があります")
        # AIF画像も画像データを保持する3次元配列であることを確認する。
        require(isinstance(AIFImage, np.ndarray), "AIFImageはnp.ndarrayである必要があります")
        require(AIFImage.ndim == 3, "AIFImageは3次元である必要があります")
        require(AIFImage.size > 0, "AIFImageは空でない必要があります")
        return {
            "depthMap": {"型": type(depthMap).__name__, "shape": depthMap.shape},
            "AIFImage": {"型": type(AIFImage).__name__, "shape": AIFImage.shape},
        }

    testCounts["個別テスト"] += 1
    runTestCase(
        "個別テスト",
        testCounts["個別テスト"],
        "alternatingMinimization",
        "alternatingMinimizationの出力契約",
        "実関数同士の接続で、戻り値数、型、次元を確認します。",
        "initialAIFImageのshape=(3, 2, 2)、FocalStackのインスタンス",
        "depthMap, AIFImage = alternatingMinimization(initialAIFImage, validFocalStack)",
        "深度は2次元、AIF画像は3次元のnp.ndarrayを返す",
        {
            "depthMap": {"型": "ndarray", "shape": (2, 2)},
            "AIFImage": {"型": "ndarray", "shape": (3, 2, 2)},
        },
        testAlternatingMinimization,
    )

    # 統合テスト1: depthFromDefocusの実関数による入出力
    def testIntegratedFlow():
        # 実際の関数へ既知のFocalStackを入力し、戻り値を直接取得する。
        actualDepthMap, actualAIFImage = depthFromDefocus(validFocalStack)
        # 任意の画像での最適解を推測せず、仕様の型・shape・有限性・値域を確認する。
        require(actualDepthMap.shape == (2, 2), "depthMapのshapeが異なります")
        require(np.issubdtype(actualDepthMap.dtype, np.floating), "depthMapの要素は浮動小数点型です")
        require(np.all(np.isfinite(actualDepthMap)) and np.all((0.1 <= actualDepthMap) & (actualDepthMap <= 10.0)), "depthMapは探索範囲内の有限値である必要があります")
        require(isinstance(actualAIFImage, np.ndarray) and actualAIFImage.shape == (3, 2, 2), "AIFImageの型・shapeが異なります")
        require(np.issubdtype(actualAIFImage.dtype, np.floating) and np.all(np.isfinite(actualAIFImage)), "AIFImageは有限な浮動小数点配列である必要があります")
        # 実際の戻り値が深度と画像値の不変条件を満たすことを確認する。
        require(np.all(actualDepthMap >= 0.0), "depthMapに負の値が含まれています")
        require(np.all(actualAIFImage >= 0.0), "AIFImageに負の値が含まれています")
        require(np.all(actualAIFImage <= 255.0), "AIFImageに255を超える値が含まれています")
        require(actualDepthMap.size > 0, "depthMapは空でない必要があります")
        require(actualAIFImage.size > 0, "AIFImageは空でない必要があります")
        return {
            "depthMapの型": type(actualDepthMap).__name__,
            "depthMapのshape": actualDepthMap.shape,
            "depthMap": actualDepthMap.tolist(),
            "AIFImageの型": type(actualAIFImage).__name__,
            "AIFImageのshape": actualAIFImage.shape,
            "AIFImage": actualAIFImage.tolist(),
        }

    testCounts["統合テスト"] += 1
    runTestCase(
        "統合テスト",
        testCounts["統合テスト"],
        "depthFromDefocus",
        "depthFromDefocusの実関数による入出力",
        "実際の関数へ既知入力を渡し、戻り値と不変条件を確認します。",
        "数値条件を満たすFocalStackのインスタンス",
        "actualDepthMap, actualAIFImage = depthFromDefocus(validFocalStack)",
        "空でない深度(2次元)とAIF画像(3次元)を返し、深度>=0、0<=画像値<=255",
        {
            "depthMapの型": "ndarray",
            "depthMapのshape": (2, 2),
            "depthMap": "np.isfinite(depthMap).all() and np.all((0.1 <= depthMap) & (depthMap <= 10.0))",
            "AIFImageの型": "ndarray",
            "AIFImageのshape": (3, 2, 2),
            "AIFImage": "np.isfinite(AIFImage).all() and np.all((0 <= AIFImage) & (AIFImage <= 255))",
        },
        testIntegratedFlow,
    )

    # 異常系テスト1〜2: nullと不適切な型に対する型エラー
    invalidFocalStacks = [
        ("null（None）入力", None, "None"),  # 異常系テスト1: null
        ("不適切なstr型入力", "focalStack", "'focalStack'"),  # 異常系テスト2: 不適切な型
    ]

    for inputName, invalidFocalStack, inputCode in invalidFocalStacks:
        # 上記リストの1要素を、独立した1テストケースとして実行する。
        def testInvalidType(value=invalidFocalStack):
            try:
                # 不正な型を入力し、対象関数が処理を続けずTypeErrorを送出することを期待する。
                depthFromDefocus(value)
            except TypeError as error:
                # 期待したTypeErrorを、実際の出力としてターミナルへ表示する。
                return f"TypeError: {error}"
            # 例外が発生しなかった場合は、型検証が機能していないため不合格とする。
            raise AssertionError("TypeErrorが発生しませんでした")

        testCounts["異常系テスト"] += 1
        runTestCase(
            "異常系テスト",
            testCounts["異常系テスト"],
            "depthFromDefocus",
            f"depthFromDefocusが{inputName}を拒否すること",
            "不正な入力型に対する処理を確認します。",
            repr(invalidFocalStack),
            f"depthFromDefocus({inputCode})",
            "TypeErrorが発生する",
            "TypeError: focalStack must be FocalStack",
            testInvalidType,
        )

    # 異常系テスト3〜9: depthFromDefocusの数値条件に対する値エラー
    invalidNumericConditions = [
        (
            "画素値が0未満",
            "img",
            np.array([[[[-1.0, 20.0], [30.0, 40.0]]], [[[40.0, 50.0], [60.0, 70.0]]]]),
            "img values must be between 0 and 255",
        ),
        (
            "画素値が255超過",
            "img",
            np.array([[[[256.0, 20.0], [30.0, 40.0]]], [[[40.0, 50.0], [60.0, 70.0]]]]),
            "img values must be between 0 and 255",
        ),
        (
            "焦点距離が0以下",
            "focalLength",
            0.0,
            "focalLength must be greater than 0",
        ),
        (
            "合焦距離に0以下を含む",
            "focusDistance",
            np.array([1.0, 0.0]),
            "focusDistance values must be greater than 0",
        ),
        (
            "レンズ開口径が0以下",
            "apertureDiameter",
            0.0,
            "apertureDiameter must be greater than 0",
        ),
        (
            "ピクセルサイズが0以下",
            "pixelSize",
            0.0,
            "pixelSize must be greater than 0",
        ),
        (
            "画像枚数と合焦距離数が不一致",
            "focusDistance",
            np.array([1.0]),
            "img count must match focusDistance count",
        ),
    ]

    for conditionName, argumentName, invalidValue, expectedMessage in invalidNumericConditions:
        # 正常な引数のうち1項目だけを異常値へ置き換え、原因を限定する。
        def testInvalidNumericValue(
            name=argumentName,
            value=invalidValue,
            message=expectedMessage,
        ):
            # 各テストで独立した正常入力を作り、対象のプロパティだけを異常値へ変更する。
            invalidStack = FocalStack(
                img=validFocalStack.img.copy(),
                focalLength=validFocalStack.focalLength,
                focusDistance=validFocalStack.focusDistance.copy(),
                apertureDiameter=validFocalStack.apertureDiameter,
                pixelSize=validFocalStack.pixelSize,
            )
            setattr(invalidStack, name, value)
            try:
                # 数値条件に違反した入力を実関数へ渡し、ValueErrorが発生することを確認する。
                depthFromDefocus(invalidStack)
            except ValueError as error:
                require(str(error) == message, "ValueErrorのメッセージが期待値と異なります")
                return f"ValueError: {error}"
            raise AssertionError("ValueErrorが発生しませんでした")

        testCounts["異常系テスト"] += 1
        runTestCase(
            "異常系テスト",
            testCounts["異常系テスト"],
            "depthFromDefocus",
            f"depthFromDefocusが{conditionName}を拒否すること",
            "光学値または画像値の数値条件に対する処理を確認します。",
            f"{argumentName}={pformat(invalidValue)}",
            "depthFromDefocus(invalidStack)",
            "ValueErrorが発生する",
            f"ValueError: {expectedMessage}",
            testInvalidNumericValue,
        )

    print(f"\n{TEST_TARGET} 集計")
    for category, count in executedTestCounts.items():
        print(f"{category}: {count}/{count}件合格")
    totalTestCount = sum(executedTestCounts.values())
    print(f"全テスト合格: {totalTestCount}/{totalTestCount}")
