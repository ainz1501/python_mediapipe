import numpy as np


GOAL_MSE = 0.01
EPOCH = 40
NEAR_DEPTH = 0.1
FAR_DEPTH = 10.0
DEPTH_SAMPLING_NUM = 100
GOLDEN_SECTION_MAX_ITERATION = 100
GOLDEN_SECTION_TOLERANCE = 0.01
POWER_ITERATION_TIMES = 100
FISTA_INITIAL_ITERATION_TIMES = 200
FISTA_ITERATION_MAGNIFICATION = 1.05
SMOOTHNESS_WEIGHT = 0.04


def _validateFocalStackValues(
    img: np.ndarray,
    focalLength: float,
    focusDistance: np.ndarray,
    apertureDiameter: float,
    pixelSize: float,
) -> None:
    # ===== 入力チェック開始 =====
    if img.ndim != 4:
        raise ValueError("img must have shape (K, C, H, W)")
    if any(size < 1 for size in img.shape):
        raise ValueError("img dimensions K, C, H, W must be greater than 0")
    if np.any(img < 0.0) or np.any(img > 255.0):
        raise ValueError("img values must be between 0 and 255")
    if focalLength <= 0.0:
        raise ValueError("focalLength must be greater than 0")
    if np.any(focusDistance <= 0.0):
        raise ValueError("focusDistance values must be greater than 0")
    if apertureDiameter <= 0.0:
        raise ValueError("apertureDiameter must be greater than 0")
    if pixelSize <= 0.0:
        raise ValueError("pixelSize must be greater than 0")
    if img.shape[0] != focusDistance.shape[0]:
        raise ValueError("img count must match focusDistance count")
    # ===== 入力チェック終了 =====


class FocalStack:
    def __init__(
        self,
        img: np.ndarray,
        focalLength: float,
        focusDistance: np.ndarray,
        apertureDiameter: float,
        pixelSize: float,
    ):
        # ===== 入力チェック開始 =====
        if not isinstance(img, np.ndarray):
            raise TypeError("img must be np.ndarray")
        if not isinstance(focalLength, float):
            raise TypeError("focalLength must be float")
        if not isinstance(focusDistance, np.ndarray):
            raise TypeError("focusDistance must be np.ndarray")
        if not isinstance(apertureDiameter, float):
            raise TypeError("apertureDiameter must be float")
        if not isinstance(pixelSize, float):
            raise TypeError("pixelSize must be float")
        if not np.issubdtype(img.dtype, np.floating):
            raise TypeError("img elements must be float")
        if not np.issubdtype(focusDistance.dtype, np.floating):
            raise TypeError("focusDistance elements must be float")
        _validateFocalStackValues(
            img,
            focalLength,
            focusDistance,
            apertureDiameter,
            pixelSize,
        )
        # ===== 入力チェック終了 =====

        # 処理フロー 7: 対応するインスタンスプロパティに入力値を保存する。
        self.img = img
        self.focalLength = focalLength
        self.focusDistance = focusDistance
        self.apertureDiameter = apertureDiameter
        self.pixelSize = pixelSize
        # 処理フロー 8: 検証済みのimg.shapeから高さと幅を保存する。
        self.imageHeight = img.shape[2]
        self.imageWidth = img.shape[3]

        # 処理フロー 9: makeAllImageの戻り値をallImgへ保存する。
        self.allImg = self.makeAllImage()

    def makeAllImage(self) -> np.ndarray:
        # 処理フロー 1: shape (C, 0)の空配列Jを作成する。
        J = np.empty((self.img.shape[1], 0), dtype=self.img.dtype)

        # 処理フロー 2: 焦点スタックのK枚を格納順に処理する。
        for imageIndex in range(self.img.shape[0]):
            # 処理フロー 3: 指定画像をshape (C, HW)へ変形する。
            flattenedImage = self.getFlattenedImage(imageIndex)

            # 処理フロー 4: 変形した画像を画素方向へ追加する。
            J = np.concatenate((J, flattenedImage), axis=1)

        # 処理フロー 5: shape (C, KHW)の連結済み行列を返す。
        return J

    def getFlattenedImage(self, imageIndex: int) -> np.ndarray:
        # ===== 入力チェック開始 =====
        if not isinstance(imageIndex, int):
            raise TypeError("imageIndex must be int")

        # 処理フロー 1: self.imgの画像枚数Kを取得する。
        imageCount = self.img.shape[0]

        # 処理フロー 2: imageIndexが0以上K未満であることを確認する。
        if imageIndex < 0 or imageIndex >= imageCount:
            raise IndexError("imageIndex must be between 0 and K - 1")
        # ===== 入力チェック終了 =====

        # 処理フロー 3: 指定されたshape (C, H, W)の画像を取得する。
        image = self.img[imageIndex]

        # 処理フロー 4: 高さと幅の軸を行優先で1つの画素軸へ変形する。
        flattenedImage = image.reshape(image.shape[0], -1).copy()

        # 処理フロー 5: shape (C, HW)の画像を返す。
        return flattenedImage


def calcPixelGradientStrength(normalizedImage: np.ndarray) -> np.ndarray:
    """仮置き: shape (H, W)の浮動小数点型ゼロ配列を返す。"""
    return np.zeros(normalizedImage.shape[1:], dtype=float)


def calcGaussianWeightedSharpness(pixelGradientStrength: np.ndarray) -> np.ndarray:
    """仮置き: 入力と同じshape (H, W)のゼロ配列を返す。"""
    return np.zeros(pixelGradientStrength.shape, dtype=float)


def calcDataCost(focalStack: FocalStack) -> np.ndarray:
    """各画像を正規化し、呼び出し先の集約結果を(K, H, W)へ格納する。"""
    # ===== 入力チェック開始 =====
    if focalStack is None:
        raise TypeError("focalStackにNoneは指定できません")
    if not isinstance(focalStack, FocalStack):
        raise TypeError("focalStackはFocalStack型である必要があります")
    if focalStack.img.ndim != 4:
        raise ValueError("focalStack.imgは(K, C, H, W)の形状である必要があります")
    if focalStack.img.shape[0] == 0:
        raise ValueError("焦点スタックには1枚以上の画像が必要です")
    if any(size < 1 for size in focalStack.img.shape):
        raise ValueError("画像枚数、チャネル数、高さ、幅はすべて1以上である必要があります")
    if not np.all((focalStack.img >= 0.0) & (focalStack.img <= 255.0)):
        raise ValueError("画像の画素値は0以上255以下である必要があります")
    # ===== 入力チェック終了 =====

    # 処理フロー 1: 焦点スタック画像と、そのshapeからK、C、H、Wを取得する。
    images = focalStack.img
    imageCount, channelCount, imageHeight, imageWidth = images.shape
    # 処理フロー 2: shape (K, H, W)のdataCostを作成する。
    dataCost = np.empty((imageCount, imageHeight, imageWidth), dtype=float)
    # 処理フロー 3: 各画像を格納順に取り出す。
    for k, image in enumerate(images):
        # 処理フロー 4: 全画素・全チャネルを255で割り、正規化する。
        normalizedImage = image / 255.0
        # 処理フロー 5: calcPixelGradientStrength()から指数変換済みの値を取得する。
        pixelGradientStrength = calcPixelGradientStrength(normalizedImage)
        # 処理フロー 6: calcGaussianWeightedSharpness()から集約結果を取得する。
        sharpness = calcGaussianWeightedSharpness(pixelGradientStrength)
        # 処理フロー 7: 追加変換せず、画像kのデータコストとして格納する。
        dataCost[k, :, :] = sharpness
        # 処理フロー 8: 次の画像について処理フロー3から7を繰り返す。
    # 処理フロー 9: 全画像のdataCostを返す。
    return dataCost


def determineLabelsByAlphaExpansion(
    dataCost: np.ndarray,
    smoothnessWeight: float,
) -> np.ndarray:
    """仮置き: shape (H, W)で全画素のラベルを0とする配列を返す。"""
    return np.zeros(dataCost.shape[1:], dtype=int)


def initAIFImage(focalStack: FocalStack) -> np.ndarray:
    """ラベルに対応する画像の同一座標から全チャネルを取得する。"""
    # ===== 入力チェック開始 =====
    if focalStack is None:
        raise TypeError("focalStackにNoneは指定できません")
    if not isinstance(focalStack, FocalStack):
        raise TypeError("focalStackはFocalStack型である必要があります")
    if focalStack.img.ndim != 4:
        raise ValueError("focalStack.imgは(K, C, H, W)の形状である必要があります")
    if focalStack.img.shape[0] == 0:
        raise ValueError("焦点スタックには1枚以上の画像が必要です")
    if any(size < 1 for size in focalStack.img.shape):
        raise ValueError("画像枚数、チャネル数、高さ、幅はすべて1以上である必要があります")
    if not np.all((focalStack.img >= 0.0) & (focalStack.img <= 255.0)):
        raise ValueError("画像の画素値は0以上255以下である必要があります")
    # ===== 入力チェック終了 =====

    # 処理フロー 1: focalStack.imgから焦点スタック画像を取得する。
    images = focalStack.img
    # 処理フロー 2: 画像のshapeからK、C、H、Wを取得する。
    imageCount, channelCount, imageHeight, imageWidth = images.shape
    # 処理フロー 3: calcDataCost()へfocalStackを渡し、dataCostを取得する。
    dataCost = calcDataCost(focalStack)
    # 処理フロー 4: determineLabelsByAlphaExpansion()からlabelMapを取得する。
    labelMap = determineLabelsByAlphaExpansion(dataCost, SMOOTHNESS_WEIGHT)
    # 処理フロー 5: shape (C, H, W)のinitialAIFImageを作成する。
    initialAIFImage = np.empty((channelCount, imageHeight, imageWidth), dtype=float)
    # 処理フロー 6: 各画素座標(y, x)の画像インデックスを取得する。
    for y in range(imageHeight):
        for x in range(imageWidth):
            imageIndex = labelMap[y, x]
            # 処理フロー 7: 選択画像の同一座標から全チャネルを格納する。
            initialAIFImage[:, y, x] = images[imageIndex, :, y, x]
    # 処理フロー 8: initialAIFImageを返す。
    return initialAIFImage


def alternatingMinimization(
    initialAIFImage: np.ndarray,
    focalStack: FocalStack,
) -> tuple[np.ndarray, np.ndarray]:
    """Return non-empty placeholder depth and AIF arrays."""
    depthMap = np.zeros(
        (focalStack.imageHeight, focalStack.imageWidth),
        dtype=float,
    )
    AIFImage = initialAIFImage.copy()
    return depthMap, AIFImage


def depthFromDefocus(
    focalStack: FocalStack,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a depth map and all-in-focus image from a focal stack."""
    if not isinstance(focalStack, FocalStack):
        raise TypeError("focalStack must be FocalStack")
    _validateFocalStackValues(
        focalStack.img,
        focalStack.focalLength,
        focalStack.focusDistance,
        focalStack.apertureDiameter,
        focalStack.pixelSize,
    )

    initialAIFImage = initAIFImage(focalStack)
    depthMap, AIFImage = alternatingMinimization(initialAIFImage, focalStack)
    return depthMap, AIFImage
