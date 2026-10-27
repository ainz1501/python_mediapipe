import sys
from pathlib import Path
from pprint import pformat

import numpy as np

# ファイルを直接実行した場合も、プロジェクトの実装をimportできるようにする。
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.modules.depthFromDefocus import FocalStack


if __name__ == "__main__":
    TEST_TARGET = "FocalStack"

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
        if actualOutput != expectedOutput:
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

    # 個別テスト1: FocalStack.getFlattenedImageの既知入出力
    def testGetFlattenedImage():
        # 指定画像を実メソッドへ渡し、チャネル軸を維持した行優先の変形結果を取得する。
        originalImages = validFocalStack.img.copy()
        actualFlattenedImage = validFocalStack.getFlattenedImage(0)
        expectedFlattenedImage = np.array(
            [
                [10.0, 40.0, 70.0, 100.0],
                [20.0, 50.0, 80.0, 110.0],
                [30.0, 60.0, 90.0, 120.0],
            ]
        )
        # 既知出力との一致と、元の焦点スタックが変更されていないことを確認する。
        np.testing.assert_array_equal(actualFlattenedImage, expectedFlattenedImage)
        returnedValues = actualFlattenedImage.copy()
        actualFlattenedImage[0, 0] = -1.0
        np.testing.assert_array_equal(validFocalStack.img, originalImages)
        return {
            "型": type(actualFlattenedImage).__name__,
            "shape": actualFlattenedImage.shape,
            "値": returnedValues.tolist(),
            "元画像のshape": validFocalStack.img.shape,
            "元画像変更なし": True,
            "戻り値は独立した配列": True,
        }

    testCounts["個別テスト"] += 1
    runTestCase(
        "個別テスト",
        testCounts["個別テスト"],
        "FocalStack.getFlattenedImage",
        "指定画像の行優先による平坦化",
        "指定した1枚を(C, H, W)から(C, HW)へ変形し、元画像を保持することを確認します。",
        "imageIndex=0、imgのshape=(2, 3, 2, 2)",
        "actualFlattenedImage = validFocalStack.getFlattenedImage(0)",
        "shape (3, 4)の既知出力を返し、元画像を変更しない",
        {
            "型": "ndarray",
            "shape": (3, 4),
            "値": [
                [10.0, 40.0, 70.0, 100.0],
                [20.0, 50.0, 80.0, 110.0],
                [30.0, 60.0, 90.0, 120.0],
            ],
            "元画像のshape": (2, 3, 2, 2),
            "元画像変更なし": True,
            "戻り値は独立した配列": True,
        },
        testGetFlattenedImage,
    )

    # 個別テスト2: FocalStack.makeAllImageの既知入出力
    def testMakeAllImage():
        # 2枚の画像を保持する実際のFocalStackから、全画像を結合するメソッドを直接実行する。
        actualAllImage = validFocalStack.makeAllImage()
        expectedAllImage = np.array(
            [
                [10.0, 40.0, 70.0, 100.0, 20.0, 50.0, 80.0, 110.0],
                [20.0, 50.0, 80.0, 110.0, 30.0, 60.0, 90.0, 120.0],
                [30.0, 60.0, 90.0, 120.0, 40.0, 70.0, 100.0, 130.0],
            ]
        )
        # 画像が入力順に欠落なく結合され、期待するshapeと値になっていることを確認する。
        np.testing.assert_array_equal(actualAllImage, expectedAllImage)
        return {
            "型": type(actualAllImage).__name__,
            "shape": actualAllImage.shape,
            "値": actualAllImage.tolist(),
        }

    testCounts["個別テスト"] += 1
    runTestCase(
        "個別テスト",
        testCounts["個別テスト"],
        "FocalStack.makeAllImage",
        "焦点スタック画像の結合",
        "2枚の画像が入力順に1つの行列へ結合されることを確認します。",
        formatInputValues({"img": validFocalStack.img}),
        "actualAllImage = validFocalStack.makeAllImage()",
        "shape (3, 8)のnp.ndarrayを既知の順序で返す",
        {
            "型": "ndarray",
            "shape": (3, 8),
            "値": [
                [10.0, 40.0, 70.0, 100.0, 20.0, 50.0, 80.0, 110.0],
                [20.0, 50.0, 80.0, 110.0, 30.0, 60.0, 90.0, 120.0],
                [30.0, 60.0, 90.0, 120.0, 40.0, 70.0, 100.0, 130.0],
            ],
        },
        testMakeAllImage,
    )

    # 個別テスト3: FocalStackの高さと幅を長方形画像から取得する。
    rectangularArguments = createFocalStackArguments({
        "img": np.array([[[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]]]),
        "focusDistance": np.array([1.0]),
    })

    def testRectangularImageInitialization():
        # 高さと幅を渡さずに初期化し、生成されたプロパティを期待値と比較する。
        focalStack = FocalStack(**rectangularArguments)
        return {
            "imageHeight": focalStack.imageHeight,
            "imageWidth": focalStack.imageWidth,
            "allImg": focalStack.allImg.tolist(),
        }

    testCounts["個別テスト"] += 1
    runTestCase(
        "個別テスト",
        testCounts["個別テスト"],
        "FocalStack.__init__",
        "画像shapeから高さと幅を設定",
        "高さと幅を省略して初期化し、非正方形画像の高さ2、幅3を確認します。",
        formatInputValues(rectangularArguments),
        "focalStack = FocalStack(**rectangularArguments)",
        "imageHeightが2、imageWidthが3、allImgが既知出力と一致する",
        {"imageHeight": 2, "imageWidth": 3,
         "allImg": [[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]]},
        testRectangularImageInitialization,
    )

    # 統合テスト1: FocalStack初期化と全プロパティの設定
    def testFocalStackInitialization():
        # 既知入力から実際のFocalStackを生成し、全プロパティを取得する。
        focalStack = FocalStack(**createFocalStackArguments())
        return {
            "img": focalStack.img.tolist(),
            "allImg": focalStack.allImg.tolist(),
            "focalLength": focalStack.focalLength,
            "focusDistance": focalStack.focusDistance.tolist(),
            "apertureDiameter": focalStack.apertureDiameter,
            "pixelSize": focalStack.pixelSize,
            "imageHeight": focalStack.imageHeight,
            "imageWidth": focalStack.imageWidth,
        }

    testCounts["統合テスト"] += 1
    runTestCase(
        "統合テスト",
        testCounts["統合テスト"],
        "FocalStack.__init__",
        "FocalStackの初期化とプロパティ設定",
        "既知入力が全プロパティへ保存され、allImgが生成されることを確認します。",
        formatInputValues(createFocalStackArguments()),
        "focalStack = FocalStack(...) then read all properties",
        "入力値と各プロパティが一致し、allImgが入力順に結合される",
        {
            "img": validFocalStack.img.tolist(),
            "allImg": validFocalStack.allImg.tolist(),
            "focalLength": 0.05,
            "focusDistance": [1.0, 2.0],
            "apertureDiameter": 0.01,
            "pixelSize": 0.000005,
            "imageHeight": 2,
            "imageWidth": 2,
        },
        testFocalStackInitialization,
    )

    # 異常系テスト1〜2: FocalStackのnullと不適切な要素型に対する型エラー
    invalidFocalStackTypes = [
        (
            "imgがnull（None）",
            {"img": None},
            "TypeError: img must be np.ndarray",
        ),
        (
            "imgの要素が不適切なint型",
            {"img": np.zeros((2, 3, 2, 2), dtype=int)},
            "TypeError: img elements must be float",
        ),
    ]

    for conditionName, replacements, expectedError in invalidFocalStackTypes:
        # 正常な初期化引数のうち、型確認の対象だけを不正な値へ置き換える。
        def testInvalidFocalStackType(
            changes=replacements,
            expected=expectedError,
        ):
            arguments = createFocalStackArguments(changes)
            try:
                FocalStack(**arguments)
            except TypeError as error:
                actualError = f"TypeError: {error}"
                require(actualError == expected, "TypeErrorの内容が期待値と異なります")
                return actualError
            raise AssertionError("TypeErrorが発生しませんでした")

        testCounts["異常系テスト"] += 1
        runTestCase(
            "異常系テスト",
            testCounts["異常系テスト"],
            "FocalStack.__init__",
            f"FocalStackが{conditionName}を拒否すること",
            "クラス初期化時の型検証を確認します。",
            formatInputValues(createFocalStackArguments(replacements)),
            "FocalStack(**arguments)",
            "TypeErrorが発生する",
            expectedError,
            testInvalidFocalStackType,
        )

    # 異常系テスト3以降: FocalStack初期化時の数値条件に対する値エラー
    invalidFocalStackValues = [
        (
            "画素値が0未満",
            {"img": np.array([[[[-1.0, 20.0], [30.0, 40.0]]], [[[40.0, 50.0], [60.0, 70.0]]]])},
            "ValueError: img values must be between 0 and 255",
        ),
        (
            "画素値が255超過",
            {"img": np.array([[[[256.0, 20.0], [30.0, 40.0]]], [[[40.0, 50.0], [60.0, 70.0]]]])},
            "ValueError: img values must be between 0 and 255",
        ),
        (
            "焦点距離が0以下",
            {"focalLength": 0.0},
            "ValueError: focalLength must be greater than 0",
        ),
        (
            "合焦距離に0以下を含む",
            {"focusDistance": np.array([1.0, 0.0])},
            "ValueError: focusDistance values must be greater than 0",
        ),
        (
            "レンズ開口径が0以下",
            {"apertureDiameter": 0.0},
            "ValueError: apertureDiameter must be greater than 0",
        ),
        (
            "ピクセルサイズが0以下",
            {"pixelSize": 0.0},
            "ValueError: pixelSize must be greater than 0",
        ),
        (
            "画像枚数と合焦距離数が不一致",
            {"focusDistance": np.array([1.0])},
            "ValueError: img count must match focusDistance count",
        ),
        (
            "imgが4次元でない",
            {"img": np.zeros((2, 3, 4), dtype=float)},
            "ValueError: img must have shape (K, C, H, W)",
        ),
    ]

    # 空の次元は、それぞれ独立した異常系ケースとして実際の初期化へ渡す。
    for axis, dimensionName in enumerate(("K", "C", "H", "W")):
        emptyShape = [2, 3, 2, 2]
        emptyShape[axis] = 0
        replacements = {"img": np.empty(tuple(emptyShape), dtype=float)}
        if axis == 0:
            replacements["focusDistance"] = np.empty((0,), dtype=float)
        invalidFocalStackValues.append((
            f"画像の次元{dimensionName}が0",
            replacements,
            "ValueError: img dimensions K, C, H, W must be greater than 0",
        ))

    for conditionName, replacements, expectedError in invalidFocalStackValues:
        # 各ケースで1つの数値条件だけを不正にし、初期化時のValueErrorを確認する。
        def testInvalidFocalStackValue(
            changes=replacements,
            expected=expectedError,
        ):
            arguments = createFocalStackArguments(changes)
            try:
                FocalStack(**arguments)
            except ValueError as error:
                actualError = f"ValueError: {error}"
                require(actualError == expected, "ValueErrorの内容が期待値と異なります")
                return actualError
            raise AssertionError("ValueErrorが発生しませんでした")

        testCounts["異常系テスト"] += 1
        runTestCase(
            "異常系テスト",
            testCounts["異常系テスト"],
            "FocalStack.__init__",
            f"FocalStackが{conditionName}を拒否すること",
            "クラス初期化時の数値条件を確認します。",
            formatInputValues(createFocalStackArguments(replacements)),
            "FocalStack(**arguments)",
            "ValueErrorが発生する",
            expectedError,
            testInvalidFocalStackValue,
        )

    invalidImageIndexes = [
        ("null（None）", None, "TypeError: imageIndex must be int"),
        ("不適切なstr型", "0", "TypeError: imageIndex must be int"),
        ("負のインデックス", -1, "IndexError: imageIndex must be between 0 and K - 1"),
        ("画像枚数K以上", 2, "IndexError: imageIndex must be between 0 and K - 1"),
    ]

    for conditionName, invalidImageIndex, expectedError in invalidImageIndexes:
        # getFlattenedImage異常系テスト: インデックスだけを不正にして例外を確認する。
        def testInvalidImageIndex(
            value=invalidImageIndex,
            expected=expectedError,
        ):
            try:
                validFocalStack.getFlattenedImage(value)
            except (TypeError, IndexError) as error:
                actualError = f"{type(error).__name__}: {error}"
                require(actualError == expected, "例外の内容が期待値と異なります")
                return actualError
            raise AssertionError("期待した例外が発生しませんでした")

        testCounts["異常系テスト"] += 1
        runTestCase(
            "異常系テスト",
            testCounts["異常系テスト"],
            "FocalStack.getFlattenedImage",
            f"getFlattenedImageが{conditionName}を拒否すること",
            "画像インデックスの型と範囲を確認します。",
            repr(invalidImageIndex),
            f"validFocalStack.getFlattenedImage({invalidImageIndex!r})",
            "仕様で定めたTypeErrorまたはIndexErrorが発生する",
            expectedError,
            testInvalidImageIndex,
        )

    print(f"\n{TEST_TARGET} 集計")
    for category, count in executedTestCounts.items():
        print(f"{category}: {count}/{count}件合格")
    totalTestCount = sum(executedTestCounts.values())
    print(f"全テスト合格: {totalTestCount}/{totalTestCount}")
