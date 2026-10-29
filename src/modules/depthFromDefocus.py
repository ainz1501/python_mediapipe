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
GAUSSIAN_MU = 13.0
GAUSSIAN_PATCH_RADIUS = int(2 * GAUSSIAN_MU)
GAUSSIAN_PATCH_SIZE = 2 * GAUSSIAN_PATCH_RADIUS + 1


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


def calcPixelGradientStrength(
    normalizedImage: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """正規化済み画像のSobel勾配を統合し、指数変換値と各中間値を返す。"""
    # ===== 入力チェック開始 =====
    if normalizedImage is None:
        raise TypeError("normalizedImageにNoneは指定できません")
    if not isinstance(normalizedImage, np.ndarray):
        raise TypeError("normalizedImageはnp.ndarray型である必要があります")
    if not np.issubdtype(normalizedImage.dtype, np.floating):
        raise TypeError("normalizedImageの要素は浮動小数点型である必要があります")
    if normalizedImage.ndim != 3:
        raise ValueError("normalizedImageは(C, H, W)の形状である必要があります")
    if any(size < 1 for size in normalizedImage.shape):
        raise ValueError("チャネル数、高さ、幅はすべて1以上である必要があります")
    if not np.all(np.isfinite(normalizedImage)) or not np.all(
        (normalizedImage >= 0.0) & (normalizedImage <= 1.0)
    ):
        raise ValueError("normalizedImageの画素値は0以上1以下の有限値である必要があります")
    # ===== 入力チェック終了 =====

    # 処理フロー 1: 水平勾配用の3×3 SobelカーネルK_xを作成する。
    kernelX = np.array([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
    # 処理フロー 2: 垂直勾配用の3×3 SobelカーネルK_yを作成する。
    kernelY = np.array([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]])
    channelCount, imageHeight, imageWidth = normalizedImage.shape
    gradientX = np.zeros((channelCount, imageHeight, imageWidth), dtype=float)
    gradientY = np.zeros_like(gradientX)

    # 処理フロー 3: 正規化済み画像から各チャネルを取り出す。
    for c, channel in enumerate(normalizedImage):
        # 処理フロー 4: 各画素と3×3カーネルの相対座標を取り出す。
        for y in range(imageHeight):
            for x in range(imageWidth):
                horizontal = 0.0
                vertical = 0.0
                for v in range(-1, 2):
                    for u in range(-1, 2):
                        referenceY = y + v
                        referenceX = x + u
                        # 処理フロー 5: 参照座標が画像範囲内か判定する。
                        inside = (
                            0 <= referenceY < imageHeight
                            and 0 <= referenceX < imageWidth
                        )
                        # 処理フロー 6: 範囲内は正規化画素値、範囲外は0へ係数を掛ける。
                        value = float(channel[referenceY, referenceX]) if inside else 0.0
                        horizontal += kernelX[v + 1, u + 1] * value
                        vertical += kernelY[v + 1, u + 1] * value
                # 処理フロー 7: 各積の総和を水平・垂直勾配へ格納する。
                gradientX[c, y, x] = horizontal
                gradientY[c, y, x] = vertical

    # 処理フロー 8: 水平・垂直勾配からチャネルごとの勾配強度を計算する。
    channelGradientStrength = np.sqrt(gradientX**2 + gradientY**2)
    # 処理フロー 9: チャネル方向のL2ノルムを計算する。
    S = np.sqrt(np.sum(channelGradientStrength**2, axis=0))
    # 処理フロー 10: 統合した勾配強度からexp(-S)を計算する。
    pixelGradientStrength = np.exp(-S)
    # 処理フロー 11: 指数変換値、S、チャネル別強度、水平勾配、垂直勾配を返す。
    return pixelGradientStrength, S, channelGradientStrength, gradientX, gradientY


def makeGaussianWeight(mu: float, patchRadius: int) -> np.ndarray:
    """正規化係数を省いたGaussian関数から、総和が1の2次元重みを作成する。"""
    # ===== 入力チェック開始 =====
    if mu is None:
        raise TypeError("muにNoneは指定できません")
    if not isinstance(mu, float):
        raise TypeError("muはfloat型である必要があります")
    if patchRadius is None:
        raise TypeError("patchRadiusにNoneは指定できません")
    if not isinstance(patchRadius, int) or isinstance(patchRadius, bool):
        raise TypeError("patchRadiusはint型である必要があります")
    if not np.isfinite(mu) or mu <= 0.0:
        raise ValueError("muは0より大きい有限値である必要があります")
    if patchRadius < 0:
        raise ValueError("patchRadiusは0以上である必要があります")
    # ===== 入力チェック終了 =====

    # 処理フロー 1: patchSizeを計算する。
    patchSize = 2 * patchRadius + 1
    # 処理フロー 2: パッチ中心を0とする整数座標を作成する。
    coordinates = np.arange(patchSize) - patchRadius
    # 処理フロー 3: 水平・垂直の座標行列を作成する。
    coordinateX, coordinateY = np.meshgrid(coordinates, coordinates, indexing="xy")
    # 処理フロー 4: 正規化係数を省いたGaussian関数を計算する。
    # 先にmuで割り、極小muの二乗による0除算を避ける。遠方の重み0は許容する。
    with np.errstate(over="ignore", under="ignore"):
        scaledX = coordinateX / mu
        scaledY = coordinateY / mu
        weights = np.exp(-0.5 * (scaledX**2 + scaledY**2))
    # 処理フロー 5: 正規化前の重みの総和を求める。
    totalWeight = np.sum(weights)
    # 処理フロー 6: 各要素を総和で割って正規化する。
    with np.errstate(under="ignore"):
        gaussianWeight = weights / totalWeight
    # 処理フロー 7: shape (patchSize, patchSize)のGaussian重みを返す。
    return gaussianWeight


def calcGaussianWeightedSharpness(pixelGradientStrength: np.ndarray) -> np.ndarray:
    """範囲外の寄与を0として、各画素のGaussian重み付き局所集約を行う。"""
    # ===== 入力チェック開始 =====
    if pixelGradientStrength is None:
        raise TypeError("pixelGradientStrengthにNoneは指定できません")
    if not isinstance(pixelGradientStrength, np.ndarray):
        raise TypeError("pixelGradientStrengthはnp.ndarray型である必要があります")
    if not np.issubdtype(pixelGradientStrength.dtype, np.floating):
        raise TypeError("pixelGradientStrengthの要素は浮動小数点型である必要があります")
    if pixelGradientStrength.ndim != 2:
        raise ValueError("pixelGradientStrengthは(H, W)の形状である必要があります")
    if any(size < 1 for size in pixelGradientStrength.shape):
        raise ValueError("高さと幅はともに1以上である必要があります")
    if not np.all(np.isfinite(pixelGradientStrength)) or not np.all(
        (pixelGradientStrength >= 0.0) & (pixelGradientStrength <= 1.0)
    ):
        raise ValueError("pixelGradientStrengthの値は0以上1以下の有限値である必要があります")
    # ===== 入力チェック終了 =====

    # 処理フロー 1: makeGaussianWeight()からGaussian重みを取得する。
    gaussianWeight = makeGaussianWeight(GAUSSIAN_MU, GAUSSIAN_PATCH_RADIUS)
    imageHeight, imageWidth = pixelGradientStrength.shape
    sharpness = np.empty((imageHeight, imageWidth), dtype=float)
    # 処理フロー 2: 全画素を取り出す。
    for y in range(imageHeight):
        for x in range(imageWidth):
            total = 0.0
            # 処理フロー 3: Gaussian重みの各相対座標を取り出す。
            for v in range(-GAUSSIAN_PATCH_RADIUS, GAUSSIAN_PATCH_RADIUS + 1):
                for u in range(-GAUSSIAN_PATCH_RADIUS, GAUSSIAN_PATCH_RADIUS + 1):
                    referenceY = y + v
                    referenceX = x + u
                    # 処理フロー 4: 参照座標が画像範囲内か判定する。
                    inside = (
                        0 <= referenceY < imageHeight
                        and 0 <= referenceX < imageWidth
                    )
                    # 処理フロー 5: 範囲内は入力値、範囲外は0へ重みを掛ける。
                    value = float(pixelGradientStrength[referenceY, referenceX]) if inside else 0.0
                    weight = gaussianWeight[v + GAUSSIAN_PATCH_RADIUS, u + GAUSSIAN_PATCH_RADIUS]
                    total += value * weight
            # 処理フロー 6: 積の総和を同じ画素位置へ格納する。
            sharpness[y, x] = total
    # 処理フロー 7: 全画素のデータコストを返す。
    return sharpness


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
        pixelGradientStrength, _, _, _, _ = calcPixelGradientStrength(normalizedImage)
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
