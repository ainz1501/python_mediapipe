import numpy as np


GOAL_MSE = 0.01
EPOCH = 40
NEAR_DEPTH = 0.1
FAR_DEPTH = 5.0
DEPTH_SAMPLING_NUM = 100
GOLDEN_SECTION_MAX_ITERATION = 100
GOLDEN_SECTION_TOLERANCE = 0.01
POWER_ITERATION_TIMES = 100
FISTA_INITIAL_ITERATION_TIMES = 200
FISTA_ITERATION_MAGNIFICATION = 1.05
SMOOTHNESS_WEIGHT = 0.04
GAUSSIAN_MU = 13.0
GAUSSIAN_PATCH_RADIUS = int(np.ceil(2 * GAUSSIAN_MU))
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
                horizontal = 0.0 # 水平勾配の初期化
                vertical = 0.0 # 垂直勾配の初期化
                # 3×3カーネルの相対座標(-1, -1)～(1, 1)を走査する。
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


def _makeGaussianWeight(mu: float) -> np.ndarray:
    """正規化係数を省いたGaussian関数から、総和が1の2次元重みを作成する。"""
    # ===== 入力チェック開始 =====
    if mu is None:
        raise TypeError("muにNoneは指定できません")
    if not isinstance(mu, float):
        raise TypeError("muはfloat型である必要があります")
    if not np.isfinite(mu) or mu <= 0.0:
        raise ValueError("muは0より大きい有限値である必要があります")
    # ===== 入力チェック終了 =====

    # 処理フロー 1: np.ceil(2 * mu)を整数へ変換してpatchRadiusを求め、patchSizeを計算する。
    patchRadius = int(np.ceil(2 * mu))
    patchSize = 2 * patchRadius + 1
    # 処理フロー 2: パッチ中心を0とする整数座標を作成する。
    coordinates = np.arange(patchSize) - patchRadius
    # 処理フロー 3: 水平・垂直の座標行列を作成する。
    coordinateX, coordinateY = np.meshgrid(coordinates, coordinates, indexing="xy")
    # 処理フロー 4: 正規化係数を省いたGaussian関数を計算する。
    # 先にmuで割り、極小muの二乗による0除算を避ける。遠方の重み0は許容する。
    with np.errstate(over="ignore", under="ignore"): # オーバーフローとアンダーフローを許容する
        scaledX = coordinateX / mu
        scaledY = coordinateY / mu
        weights = np.exp(-0.5 * (scaledX**2 + scaledY**2))
    # 処理フロー 5: 正規化前の重みの総和を求める。
    totalWeight = np.sum(weights)
    # 処理フロー 6: 各要素を総和で割って正規化する。
    with np.errstate(under="ignore"): # アンダーフローのみ許容する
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

    # 処理フロー 1: _makeGaussianWeight(mu)へmuのみを渡し、Gaussian重みを取得する。
    gaussianWeight = _makeGaussianWeight(GAUSSIAN_MU)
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
        # print(f"calculating data cost for image {k + 1} of {imageCount}")  # デバッグ用の進捗表示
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
    """ラベル0から候補を順に仮置きし、総コストが減少する更新だけを採用する。"""
    # ===== 入力チェック開始 =====
    if dataCost is None:
        raise TypeError("dataCostにNoneは指定できません")
    if not isinstance(dataCost, np.ndarray):
        raise TypeError("dataCostはnp.ndarray型である必要があります")
    if not np.issubdtype(dataCost.dtype, np.floating):
        raise TypeError("dataCostの要素は浮動小数点型である必要があります")
    if dataCost.ndim != 3:
        raise ValueError("dataCostは(K, H, W)の形状である必要があります")
    if any(size < 1 for size in dataCost.shape):
        raise ValueError("K、H、Wは全て1以上である必要があります")
    if not np.all(np.isfinite(dataCost)):
        raise ValueError("dataCostの要素は有限値である必要があります")
    if smoothnessWeight is None:
        raise TypeError("smoothnessWeightにNoneは指定できません")
    if not isinstance(smoothnessWeight, float):
        raise TypeError("smoothnessWeightはfloat型である必要があります")
    if not np.isfinite(smoothnessWeight):
        raise ValueError("smoothnessWeightは有限値である必要があります")
    if smoothnessWeight < 0.0:
        raise ValueError("smoothnessWeightは0以上である必要があります")
    # ===== 入力チェック終了 =====

    # 処理フロー 1: dataCostのshapeからK、H、Wを取得する。
    labelCount, imageHeight, imageWidth = dataCost.shape
    # 処理フロー 2: 入力チェック済みのdataCostを全ラベル・全画素の参照に使用する。
    # 処理フロー 3: 全画素をラベル0で初期化し、現在のラベル番号nを0とする。
    labelMap = np.zeros((imageHeight, imageWidth), dtype=int)
    n = 0
    # 処理フロー 4: 初期ラベルの総コストをcurrentCostとして取得する。
    currentCost = calcTotalCost(dataCost, labelMap, smoothnessWeight)
    while n + 1 < labelCount:
        # print(f"Now label {n + 1} of {labelCount - 1}")  # デバッグ用の進捗表示
        # 処理フロー 5: 候補が存在する場合、現在のラベルマップを複製する。
        temporaryLabelMap = labelMap.copy()
        for y in range(imageHeight):
            for x in range(imageWidth):
                # 処理フロー 6: 現在のラベルと候補n + 1のデータコストを比較する。
                currentDataCost = dataCost[labelMap[y, x], y, x]
                candidateDataCost = dataCost[n + 1, y, x]
                # 処理フロー 7: 候補のデータコストが小さい画素だけを仮置きする。
                if candidateDataCost < currentDataCost:
                    temporaryLabelMap[y, x] = n + 1
        # 処理フロー 8: 仮置きラベルの総コストをtemporaryCostとして取得する。
        temporaryCost = calcTotalCost(dataCost, temporaryLabelMap, smoothnessWeight)
        # 処理フロー 9: 総コストが厳密に減少する場合だけ採用する。
        if temporaryCost < currentCost:
            labelMap = temporaryLabelMap
            currentCost = temporaryCost
        # 処理フロー 10: nを増やし、残りの候補について処理フロー5から9を繰り返す。
        n += 1
    # 処理フロー 11: 全候補の処理後にlabelMapを返す。
    return labelMap


def calcTotalCost(
    dataCost: np.ndarray,
    labelMap: np.ndarray,
    smoothnessWeight: float,
) -> float:
    """指定ラベルのデータ項と、右・下の隣接ラベル差の重み付き総和を返す。"""
    # ===== 入力チェック開始 =====
    if dataCost is None:
        raise TypeError("dataCostにNoneは指定できません")
    if not isinstance(dataCost, np.ndarray):
        raise TypeError("dataCostはnp.ndarray型である必要があります")
    if not np.issubdtype(dataCost.dtype, np.floating):
        raise TypeError("dataCostの要素は浮動小数点型である必要があります")
    if dataCost.ndim != 3:
        raise ValueError("dataCostは(K, H, W)の形状である必要があります")
    if any(size < 1 for size in dataCost.shape):
        raise ValueError("K、H、Wは全て1以上である必要があります")
    if not np.all(np.isfinite(dataCost)):
        raise ValueError("dataCostの要素は有限値である必要があります")
    if labelMap is None:
        raise TypeError("labelMapにNoneは指定できません")
    if not isinstance(labelMap, np.ndarray):
        raise TypeError("labelMapはnp.ndarray型である必要があります")
    if not np.issubdtype(labelMap.dtype, np.integer):
        raise TypeError("labelMapの要素は整数型である必要があります")
    if labelMap.ndim != 2:
        raise ValueError("labelMapは(H, W)の形状である必要があります")
    if labelMap.shape != dataCost.shape[1:]:
        raise ValueError("labelMapのshapeはdataCostの(H, W)と一致する必要があります")
    if not np.all((labelMap >= 0) & (labelMap < dataCost.shape[0])):
        raise ValueError("ラベルは0以上K - 1以下である必要があります")
    if smoothnessWeight is None:
        raise TypeError("smoothnessWeightにNoneは指定できません")
    if not isinstance(smoothnessWeight, float):
        raise TypeError("smoothnessWeightはfloat型である必要があります")
    if not np.isfinite(smoothnessWeight):
        raise ValueError("smoothnessWeightは有限値である必要があります")
    if smoothnessWeight < 0.0:
        raise ValueError("smoothnessWeightは0以上である必要があります")
    # ===== 入力チェック終了 =====

    # 処理フロー 1: dataCostのshapeからK、H、Wを取得する。
    labelCount, imageHeight, imageWidth = dataCost.shape
    # 処理フロー 2: 画像内の右隣と下隣だけから隣接画素組リストを作成する。
    neighbors = []
    for y in range(imageHeight):
        for x in range(imageWidth):
            if x + 1 < imageWidth:
                neighbors.append(((y, x), (y, x + 1)))
            if y + 1 < imageHeight:
                neighbors.append(((y, x), (y + 1, x)))
    # 処理フロー 3: データ項と平滑化項を0で初期化する。
    dataTerm = 0.0
    smoothnessTerm = 0
    # 処理フロー 4: 各画素座標をfor文で取り出す。
    for y in range(imageHeight):
        for x in range(imageWidth):
            # 処理フロー 5: 指定ラベルのデータコストを加算する。
            dataTerm += float(dataCost[int(labelMap[y, x]), y, x])
    # 処理フロー 6: 隣接画素組のラベル差の絶対値を加算する。
    for first, second in neighbors:
        smoothnessTerm += abs(int(labelMap[first]) - int(labelMap[second]))
    # 処理フロー 7: データ項と重み付き平滑化項を合計する。
    totalCost = dataTerm + smoothnessWeight * smoothnessTerm
    # 処理フロー 8: 総コストをPythonのfloat型で返す。
    return float(totalCost)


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


def makeGaussianBlurKernel(
    depth: float, focalLength: float, focusDistance: float,
    apertureDiameter: float, pixelSize: float,
    maxKernelSize: int = 17, minBlurRadius: int = 2,
) -> np.ndarray:
    """光学値からボケ半径を求め、総和1の局所Gaussianカーネルを返す。"""
    # ===== 入力チェック開始 =====
    for name, value in (
        ("depth", depth), ("focalLength", focalLength), ("focusDistance", focusDistance),
        ("apertureDiameter", apertureDiameter), ("pixelSize", pixelSize),
    ):
        if value is None:
            raise TypeError(f"{name}にNoneは指定できません")
        if not isinstance(value, (float, np.floating)):
            raise TypeError(f"{name}は浮動小数点スカラーである必要があります")
        if not np.isfinite(value):
            raise ValueError(f"{name}は有限値である必要があります")
        if value <= 0.0:
            raise ValueError(f"{name}は0より大きい必要があります")
    if focusDistance <= focalLength:
        raise ValueError("focusDistanceはfocalLengthより大きい必要があります")
    for name, value in (("maxKernelSize", maxKernelSize), ("minBlurRadius", minBlurRadius)):
        if value is None:
            raise TypeError(f"{name}にNoneは指定できません")
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"{name}はint型である必要があります")
    if maxKernelSize < 1 or maxKernelSize % 2 == 0:
        raise ValueError("maxKernelSizeは1以上の奇数である必要があります")
    if minBlurRadius < 0:
        raise ValueError("minBlurRadiusは0以上である必要があります")
    # ===== 入力チェック終了 =====

    # 処理フロー 1: 錯乱円の実直径bとpixel単位の半径sigmaを計算する。
    b = apertureDiameter * abs(depth - focusDistance) / depth * focalLength / (focusDistance - focalLength)
    sigma = b / (2 * pixelSize)
    # 処理フロー 2: 半径rとカーネル配列を用意する。
    r = maxKernelSize // 2
    blurKernel = np.zeros((maxKernelSize, maxKernelSize), dtype=float)
    # 処理フロー 3: 半径0または閾値未満なら中心だけ1として返す。
    if sigma == 0.0 or sigma < minBlurRadius:
        blurKernel[r, r] = 1.0
        return blurKernel
    # 処理フロー 4: 相対座標のGaussian値を[v+r, u+r]へ格納する。
    # sigmaの二乗の桁あふれを避けるため、同値な座標/sigmaの式を使う。
    with np.errstate(over="ignore", under="ignore"):
        for v in range(-r, r + 1):
            for u in range(-r, r + 1):
                scaledX = np.divide(u, sigma)
                scaledY = np.divide(v, sigma)
                blurKernel[v + r, u + r] = np.exp(-0.5 * (scaledX**2 + scaledY**2))
    # 処理フロー 5: 全要素の合計で割り、総和1へ正規化する。
    blurKernel /= np.sum(blurKernel)
    # 処理フロー 6: 正規化したカーネル配列を返す。
    return blurKernel


def calcBlurPixel(AIFImage: np.ndarray, blurKernel: np.ndarray, x: int, y: int) -> np.ndarray:
    """画像外を0として、指定画素の全チャネルの局所積和を返す。"""
    # ===== 入力チェック開始 =====
    for name, array, shape in (("AIFImage", AIFImage, "(C, H, W)"),
                               ("blurKernel", blurKernel, "(N, N)")):
        if array is None:
            raise TypeError(f"{name}にNoneは指定できません")
        if not isinstance(array, np.ndarray):
            raise TypeError(f"{name}はnp.ndarray型である必要があります")
        if not np.issubdtype(array.dtype, np.floating):
            raise TypeError(f"{name}の要素は浮動小数点型である必要があります")
        if array.ndim != (3 if name == "AIFImage" else 2):
            raise ValueError(f"{name}は{shape}の形状である必要があります")
        if any(size == 0 for size in array.shape):
            raise ValueError(f"{name}の各軸は1以上である必要があります")
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name}の要素は有限値である必要があります")
    if np.any(AIFImage < 0) or np.any(AIFImage > 255):
        raise ValueError("AIFImageの値は0以上255以下である必要があります")
    if blurKernel.shape[0] != blurKernel.shape[1] or blurKernel.shape[0] % 2 == 0:
        raise ValueError("blurKernelは一辺が奇数の正方形である必要があります")
    if np.any(blurKernel < 0):
        raise ValueError("blurKernelの値は0以上である必要があります")
    if not np.isclose(np.sum(blurKernel), 1.0, rtol=0.0, atol=1e-4):
        raise ValueError("blurKernelの総和は許容誤差1e-4以内で1である必要があります")
    for name, coordinate, size in (("x", x, AIFImage.shape[2]), ("y", y, AIFImage.shape[1])):
        if type(coordinate) is not int:
            raise TypeError(f"{name}はint型である必要があります")
        if not 0 <= coordinate < size:
            raise ValueError(f"{name}は0以上対応する画像サイズ未満である必要があります")
    # ===== 入力チェック終了 =====

    # 処理フロー 1: 入力を受け取り、チャネルごとの集計配列を0で初期化する。
    blurPixel = np.zeros(AIFImage.shape[0], dtype=float)
    # 処理フロー 2: カーネル中心を求める。
    r = blurKernel.shape[0] // 2
    # 処理フロー 3: 相対座標u・vをそれぞれ-rからrまで取り出す。
    for v in range(-r, r + 1):
        for u in range(-r, r + 1):
            # 処理フロー 4: 参照座標が画像の範囲内か判定する。
            inside = 0 <= y + v < AIFImage.shape[1] and 0 <= x + u < AIFImage.shape[2]
            # 処理フロー 5: カーネルを反転せず、画像値または範囲外の0と掛ける。
            pixel = AIFImage[:, y + v, x + u] if inside else 0.0
            product = blurKernel[v + r, u + r] * pixel
            # 処理フロー 6: 積をチャネルごとに合計する。再正規化は行わない。
            blurPixel += product
    # 処理フロー 7: 合計値が255を超えるチャネルだけ255にする。
    blurPixel = np.minimum(blurPixel, 255.0)
    # 処理フロー 8: 入力画像の要素型を保持した(C,)の配列を返す。
    return blurPixel.astype(AIFImage.dtype)


def gridSearch(
    AIFImage: np.ndarray, focalStack: FocalStack, y: int, x: int,
    maxKernelSize: int = 17, near: float = 0.1, far: float = 10.0,
    SamplingNum: int = 100,
) -> tuple[float, float, np.ndarray]:
    """候補ごとの画素MSEを比較し、最適候補の前後の深度と候補順のMSE配列を返す。"""
    # ===== 入力チェック開始 =====
    if AIFImage is None:
        raise TypeError("AIFImageにNoneは指定できません")
    if focalStack is None:
        raise TypeError("focalStackにNoneは指定できません")
    if not isinstance(focalStack, FocalStack):
        raise TypeError("focalStackはFocalStack型である必要があります")
    for name, image, dimensions in (
        ("AIFImage", AIFImage, 3), ("focalStack.img", focalStack.img, 4),
    ):
        if not isinstance(image, np.ndarray):
            raise TypeError(f"{name}はnp.ndarray型である必要があります")
        if not np.issubdtype(image.dtype, np.floating):
            raise TypeError(f"{name}の要素は浮動小数点型である必要があります")
        if image.ndim != dimensions:
            shape = "(C, H, W)" if dimensions == 3 else "(K, C, H, W)"
            raise ValueError(f"{name}は{shape}の形状である必要があります")
        if any(size < 1 for size in image.shape):
            raise ValueError(f"{name}の各軸は1以上である必要があります")
        if not np.all(np.isfinite(image)):
            raise ValueError(f"{name}の要素は有限値である必要があります")
        if not np.all((image >= 0.0) & (image <= 255.0)):
            raise ValueError(f"{name}の値は0以上255以下である必要があります")
    if AIFImage.shape != focalStack.img.shape[1:]:
        raise ValueError("AIFImageのshapeはfocalStack.imgの(C, H, W)と一致する必要があります")
    for name in ("focalLength", "apertureDiameter", "pixelSize"):
        value = getattr(focalStack, name)
        if not isinstance(value, float):
            raise TypeError(f"focalStack.{name}はfloat型である必要があります")
        if not np.isfinite(value):
            raise ValueError(f"focalStack.{name}は有限値である必要があります")
        if value <= 0.0:
            raise ValueError(f"focalStack.{name}は0より大きい必要があります")
    if not isinstance(focalStack.focusDistance, np.ndarray):
        raise TypeError("focalStack.focusDistanceはnp.ndarray型である必要があります")
    if not np.issubdtype(focalStack.focusDistance.dtype, np.floating):
        raise TypeError("focalStack.focusDistanceの要素は浮動小数点型である必要があります")
    if focalStack.focusDistance.shape != (focalStack.img.shape[0],):
        raise ValueError("focalStack.focusDistanceは画像枚数Kに一致する(K,)の形状である必要があります")
    if not np.all(np.isfinite(focalStack.focusDistance)):
        raise ValueError("focalStack.focusDistanceの要素は有限値である必要があります")
    if np.any(focalStack.focusDistance <= 0.0):
        raise ValueError("focalStack.focusDistanceの要素は0より大きい必要があります")
    for name, value in (("y", y), ("x", x), ("maxKernelSize", maxKernelSize), ("SamplingNum", SamplingNum)):
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"{name}はint型である必要があります")
    if not 0 <= y < focalStack.img.shape[2]:
        raise ValueError("yは0以上画像の高さH未満である必要があります")
    if not 0 <= x < focalStack.img.shape[3]:
        raise ValueError("xは0以上画像の幅W未満である必要があります")
    if maxKernelSize < 1 or maxKernelSize % 2 == 0:
        raise ValueError("maxKernelSizeは1以上の奇数である必要があります")
    if SamplingNum < 2:
        raise ValueError("SamplingNumは2以上である必要があります")
    for name, value in (("near", near), ("far", far)):
        if not isinstance(value, float):
            raise TypeError(f"{name}はfloat型である必要があります")
        if not np.isfinite(value):
            raise ValueError(f"{name}は有限値である必要があります")
    if not 0.0 < near < far:
        raise ValueError("深度範囲は0 < near < farを満たす必要があります")
    # ===== 入力チェック終了 =====

    # 処理フロー 1: 両端を含む昇順の深度候補を作成する。
    depthSamples = np.linspace(near, far, SamplingNum)
    # 処理フロー 2: 候補ごとのMSE保存用配列を用意する。
    MSEResult = np.empty(SamplingNum, dtype=float)
    imageCount, channelCount = focalStack.img.shape[:2]
    # 処理フロー 3: 各候補を取り出し、画素値の内部行列を用意する。
    for i, depth in enumerate(depthSamples):
        # print(f"Now depth index {i + 1} of {SamplingNum}")  # デバッグ用の進捗表示
        focalPixels = np.empty((imageCount, channelCount), dtype=focalStack.img.dtype)
        blurPixels = np.empty((imageCount, channelCount), dtype=AIFImage.dtype)
        # 処理フロー 4: 各画像の対象画素の全チャネル値を格納する。
        for k, image in enumerate(focalStack.img):
            focalPixels[k] = image[:, y, x]
            # 処理フロー 5: 光学パラメータと候補深度から局所カーネルを取得する。
            blurKernel = makeGaussianBlurKernel(
                depth, focalStack.focalLength, focalStack.focusDistance[k],
                focalStack.apertureDiameter, focalStack.pixelSize,
                maxKernelSize=maxKernelSize, minBlurRadius=2,
            )
            # 処理フロー 6: 対象画素の畳み込み結果を画像順に格納する。
            blurPixels[k] = calcBlurPixel(AIFImage, blurKernel, x, y)
        # 処理フロー 7: 全画像の画素行列を転置し、候補のMSEを保存する。
        mse = calcMSE(blurPixels.T, focalPixels.T)
        MSEResult[i] = mse
    # 処理フロー 8: 最小MSEの候補を取得する。同点では先頭を選ぶ。
    optMSEIdx = int(np.argmin(MSEResult))
    # 処理フロー 9: 先頭・末尾・内部に応じて近側と遠側の候補を選ぶ。
    if optMSEIdx == 0:
        optNear, optFar = depthSamples[0], depthSamples[1]
    elif optMSEIdx == SamplingNum - 1:
        optNear, optFar = depthSamples[-2], depthSamples[-1]
    else:
        optNear, optFar = depthSamples[optMSEIdx - 1], depthSamples[optMSEIdx + 1]
    # 処理フロー 10: 近側・遠側のPython float値と候補順のMSE配列を返す。
    return float(optNear), float(optFar), MSEResult

def goldenSectionSearch(
    optNear: float, optFar: float, AIFImage: np.ndarray,
    focalStack: FocalStack, y: int, x: int,
    maxIteretionLim: int = 100, comvergenceTolerance: float = 0.01,
) -> float:
    """黄金比で区間を更新し、最終評価点のうちMSEが小さい深度を返す。"""
    # ===== 入力チェック開始 =====
    if AIFImage is None:
        raise TypeError("AIFImageにNoneは指定できません")
    if focalStack is None:
        raise TypeError("focalStackにNoneは指定できません")
    if not isinstance(focalStack, FocalStack):
        raise TypeError("focalStackはFocalStack型である必要があります")
    for name, image, dimensions in (
        ("AIFImage", AIFImage, 3), ("focalStack.img", focalStack.img, 4),
    ):
        if not isinstance(image, np.ndarray):
            raise TypeError(f"{name}はnp.ndarray型である必要があります")
        if not np.issubdtype(image.dtype, np.floating):
            raise TypeError(f"{name}の要素は浮動小数点型である必要があります")
        if image.ndim != dimensions:
            shape = "(C, H, W)" if dimensions == 3 else "(K, C, H, W)"
            raise ValueError(f"{name}は{shape}の形状である必要があります")
        if any(size < 1 for size in image.shape):
            raise ValueError(f"{name}の各軸は1以上である必要があります")
        if not np.all(np.isfinite(image)):
            raise ValueError(f"{name}の要素は有限値である必要があります")
        if not np.all((image >= 0.0) & (image <= 255.0)):
            raise ValueError(f"{name}の値は0以上255以下である必要があります")
    if AIFImage.shape != focalStack.img.shape[1:]:
        raise ValueError("AIFImageのshapeはfocalStack.imgの(C, H, W)と一致する必要があります")
    for name in ("focalLength", "apertureDiameter", "pixelSize"):
        value = getattr(focalStack, name)
        if not isinstance(value, float):
            raise TypeError(f"focalStack.{name}はfloat型である必要があります")
        if not np.isfinite(value):
            raise ValueError(f"focalStack.{name}は有限値である必要があります")
        if value <= 0.0:
            raise ValueError(f"focalStack.{name}は0より大きい必要があります")
    if not isinstance(focalStack.focusDistance, np.ndarray):
        raise TypeError("focalStack.focusDistanceはnp.ndarray型である必要があります")
    if not np.issubdtype(focalStack.focusDistance.dtype, np.floating):
        raise TypeError("focalStack.focusDistanceの要素は浮動小数点型である必要があります")
    if focalStack.focusDistance.shape != (focalStack.img.shape[0],):
        raise ValueError("focalStack.focusDistanceは画像枚数Kに一致する(K,)の形状である必要があります")
    if not np.all(np.isfinite(focalStack.focusDistance)):
        raise ValueError("focalStack.focusDistanceの要素は有限値である必要があります")
    if np.any(focalStack.focusDistance <= 0.0):
        raise ValueError("focalStack.focusDistanceの要素は0より大きい必要があります")
    for name, value in (("optNear", optNear), ("optFar", optFar), ("comvergenceTolerance", comvergenceTolerance)):
        if not isinstance(value, float):
            raise TypeError(f"{name}はfloat型である必要があります")
        if not np.isfinite(value):
            raise ValueError(f"{name}は有限値である必要があります")
    if not 0.0 < optNear < optFar:
        raise ValueError("探索区間は0 < optNear < optFarを満たす必要があります")
    if not isinstance(maxIteretionLim, int) or isinstance(maxIteretionLim, bool):
        raise TypeError("maxIteretionLimはint型である必要があります")
    if maxIteretionLim < 1:
        raise ValueError("maxIteretionLimは1以上である必要があります")
    if comvergenceTolerance < 0.0:
        raise ValueError("comvergenceToleranceは0以上である必要があります")
    for name, value, size in (("y", y, AIFImage.shape[1]), ("x", x, AIFImage.shape[2])):
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"{name}はint型である必要があります")
        if not 0 <= value < size:
            axis = "高さH" if name == "y" else "幅W"
            raise ValueError(f"{name}は0以上画像の{axis}未満である必要があります")
    if np.any(focalStack.focusDistance <= focalStack.focalLength):
        raise ValueError("focalStack.focusDistanceはfocalLengthより大きい必要があります")
    # ===== 入力チェック終了 =====

    # 処理フロー 1: 探索区間・画像全体・対象座標・反復条件を受け取る。
    # 処理フロー 2: 探索区間と反復回数を初期化する。
    Z1, Z2 = optNear, optFar
    iterationCount = 0
    # 処理フロー 3: 黄金比を求める。
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    while True:
        # print(f"Golden Section Search Iteration {iterationCount + 1}")  # デバッグ用の進捗表示
        # 処理フロー 4: 現在の区間で左側の評価点Z3を求める。
        # (Z2 + phi * Z1)/(1 + phi)の同値式で、積の桁あふれを避ける。
        Z3 = Z1 + (Z2 - Z1) / (1.0 + phi)
        # 処理フロー 5: 右側の評価点Z4を求める。
        Z4 = Z1 + (Z2 - Z3)
        # 処理フロー 6: Z3における対象画素のMSEを取得する。
        e3 = calcDepthMSE(Z3, AIFImage, focalStack, y, x)
        # 処理フロー 7: 同じ条件でZ4におけるMSEを取得する。
        e4 = calcDepthMSE(Z4, AIFImage, focalStack, y, x)
        # 処理フロー 8: MSEを比較し、同点なら左側の区間を残す。
        if e4 < e3:
            Z1 = Z3
        else:
            Z2 = Z4
        # 処理フロー 9: 反復回数を1増やす。
        iterationCount += 1
        # 処理フロー 10: 反復上限またはMSE閾値に達したら終了する。
        if iterationCount >= maxIteretionLim or min(e3, e4) <= comvergenceTolerance:
            break
    # 処理フロー 11: 最終反復でMSEが小さい深度を返し、同点はZ3を選ぶ。
    return float(Z4 if e4 < e3 else Z3)


def calcDepthMSE(
    depth: float, AIFImage: np.ndarray, focalStack: FocalStack, y: int, x: int,
) -> float:
    """候補深度から対象画素を生成し、全画像・全チャネルのMSEを返す。"""
    # ===== 入力チェック開始 =====
    if AIFImage is None:
        raise TypeError("AIFImageにNoneは指定できません")
    if focalStack is None:
        raise TypeError("focalStackにNoneは指定できません")
    if not isinstance(focalStack, FocalStack):
        raise TypeError("focalStackはFocalStack型である必要があります")
    for name, image, dimensions in (
        ("AIFImage", AIFImage, 3), ("focalStack.img", focalStack.img, 4),
    ):
        if not isinstance(image, np.ndarray):
            raise TypeError(f"{name}はnp.ndarray型である必要があります")
        if not np.issubdtype(image.dtype, np.floating):
            raise TypeError(f"{name}の要素は浮動小数点型である必要があります")
        if image.ndim != dimensions:
            shape = "(C, H, W)" if dimensions == 3 else "(K, C, H, W)"
            raise ValueError(f"{name}は{shape}の形状である必要があります")
        if any(size < 1 for size in image.shape):
            raise ValueError(f"{name}の各軸は1以上である必要があります")
        if not np.all(np.isfinite(image)):
            raise ValueError(f"{name}の要素は有限値である必要があります")
        if not np.all((image >= 0.0) & (image <= 255.0)):
            raise ValueError(f"{name}の値は0以上255以下である必要があります")
    if AIFImage.shape != focalStack.img.shape[1:]:
        raise ValueError("AIFImageのshapeはfocalStack.imgの(C, H, W)と一致する必要があります")
    for name in ("focalLength", "apertureDiameter", "pixelSize"):
        value = getattr(focalStack, name)
        if not isinstance(value, float):
            raise TypeError(f"focalStack.{name}はfloat型である必要があります")
        if not np.isfinite(value):
            raise ValueError(f"focalStack.{name}は有限値である必要があります")
        if value <= 0.0:
            raise ValueError(f"focalStack.{name}は0より大きい必要があります")
    if not isinstance(focalStack.focusDistance, np.ndarray):
        raise TypeError("focalStack.focusDistanceはnp.ndarray型である必要があります")
    if not np.issubdtype(focalStack.focusDistance.dtype, np.floating):
        raise TypeError("focalStack.focusDistanceの要素は浮動小数点型である必要があります")
    if focalStack.focusDistance.shape != (focalStack.img.shape[0],):
        raise ValueError("focalStack.focusDistanceは画像枚数Kに一致する(K,)の形状である必要があります")
    if not np.all(np.isfinite(focalStack.focusDistance)):
        raise ValueError("focalStack.focusDistanceの要素は有限値である必要があります")
    if np.any(focalStack.focusDistance <= 0.0):
        raise ValueError("focalStack.focusDistanceの要素は0より大きい必要があります")
    if depth is None:
        raise TypeError("depthにNoneは指定できません")
    if not isinstance(depth, (float, np.floating)):
        raise TypeError("depthは浮動小数点スカラーである必要があります")
    if not np.isfinite(depth):
        raise ValueError("depthは有限値である必要があります")
    if depth <= 0.0:
        raise ValueError("depthは0より大きい必要があります")
    for name, value, size in (("y", y, AIFImage.shape[1]), ("x", x, AIFImage.shape[2])):
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"{name}はint型である必要があります")
        if not 0 <= value < size:
            axis = "高さH" if name == "y" else "幅W"
            raise ValueError(f"{name}は0以上画像の{axis}未満である必要があります")
    if np.any(focalStack.focusDistance <= focalStack.focalLength):
        raise ValueError("focalStack.focusDistanceはfocalLengthより大きい必要があります")
    # ===== 入力チェック終了 =====

    # 処理フロー 1: K・Cを取得し、元画素・生成画素の格納用配列を用意する。
    K, C = focalStack.img.shape[:2]
    focalPixels = np.empty((K, C), dtype=float)
    blurPixels = np.empty((K, C), dtype=float)
    # 処理フロー 2: 各画像の対象画素の全チャネル値を格納する。
    for k, image in enumerate(focalStack.img):
        focalPixels[k] = image[:, y, x]
        # 処理フロー 3: デフォルト設定を使い、同じ画像の光学値からカーネルを取得する。
        blurKernel = makeGaussianBlurKernel(
            depth, focalStack.focalLength, focalStack.focusDistance[k],
            focalStack.apertureDiameter, focalStack.pixelSize,
        )
        # 処理フロー 4: x・yの順に渡し、生成した全チャネル値を格納する。
        blurPixels[k] = calcBlurPixel(AIFImage, blurKernel, x, y)
    # 処理フロー 5: 両配列を(C,K)へ転置し、全画像・全チャネルのMSEを取得する。
    MSE = calcMSE(blurPixels.T, focalPixels.T)
    # 処理フロー 6: 取得したMSEを返す。
    return MSE


def optimizeDepthMap(AIFImage: np.ndarray, focalStack: FocalStack) -> np.ndarray:
    """各画素で粗い探索と詳細探索を呼び出し、深度マップへ格納する。"""
    # ===== 入力チェック開始 =====
    if AIFImage is None:
        raise TypeError("AIFImageにNoneは指定できません")
    if focalStack is None:
        raise TypeError("focalStackにNoneは指定できません")
    if not isinstance(focalStack, FocalStack):
        raise TypeError("focalStackはFocalStack型である必要があります")
    for name, image, dimensions in (
        ("AIFImage", AIFImage, 3), ("focalStack.img", focalStack.img, 4),
    ):
        if not isinstance(image, np.ndarray):
            raise TypeError(f"{name}はnp.ndarray型である必要があります")
        if not np.issubdtype(image.dtype, np.floating):
            raise TypeError(f"{name}の要素は浮動小数点型である必要があります")
        if image.ndim != dimensions:
            shape = "(C, H, W)" if dimensions == 3 else "(K, C, H, W)"
            raise ValueError(f"{name}は{shape}の形状である必要があります")
        if any(size < 1 for size in image.shape):
            raise ValueError(f"{name}の各軸は1以上である必要があります")
        if not np.all(np.isfinite(image)):
            raise ValueError(f"{name}の要素は有限値である必要があります")
        if not np.all((image >= 0.0) & (image <= 255.0)):
            raise ValueError(f"{name}の値は0以上255以下である必要があります")
    if AIFImage.shape != focalStack.img.shape[1:]:
        raise ValueError("AIFImageのshapeはfocalStack.imgの(C, H, W)と一致する必要があります")
    for name in ("focalLength", "apertureDiameter", "pixelSize"):
        value = getattr(focalStack, name)
        if not isinstance(value, float):
            raise TypeError(f"focalStack.{name}はfloat型である必要があります")
        if not np.isfinite(value):
            raise ValueError(f"focalStack.{name}は有限値である必要があります")
        if value <= 0.0:
            raise ValueError(f"focalStack.{name}は0より大きい必要があります")
    if not isinstance(focalStack.focusDistance, np.ndarray):
        raise TypeError("focalStack.focusDistanceはnp.ndarray型である必要があります")
    if not np.issubdtype(focalStack.focusDistance.dtype, np.floating):
        raise TypeError("focalStack.focusDistanceの要素は浮動小数点型である必要があります")
    if focalStack.focusDistance.shape != (focalStack.img.shape[0],):
        raise ValueError("focalStack.focusDistanceは画像枚数Kに一致する(K,)の形状である必要があります")
    if not np.all(np.isfinite(focalStack.focusDistance)):
        raise ValueError("focalStack.focusDistanceの要素は有限値である必要があります")
    if np.any(focalStack.focusDistance <= 0.0):
        raise ValueError("focalStack.focusDistanceの要素は0より大きい必要があります")
    # ===== 入力チェック終了 =====

    # 処理フロー 1: H、Wを取得し、深度マップを0で初期化する。
    imageHeight, imageWidth = focalStack.img.shape[2:]
    depthMap = np.zeros((imageHeight, imageWidth), dtype=float)
    # 処理フロー 2: 各画素位置(y, x)を取り出し、処理フロー3から5を行う。
    for y in range(imageHeight):
        for x in range(imageWidth):
            # 処理フロー 3: gridSearch()から最適候補の前後の深度を取得する。
            optNear, optFar, _ = gridSearch(
                AIFImage, focalStack, y, x,
                maxKernelSize=17, near=NEAR_DEPTH, far=FAR_DEPTH,
                SamplingNum=DEPTH_SAMPLING_NUM,
            )
            # 処理フロー 4: goldenSectionSearch()から1画素の深度を取得する。
            depth = goldenSectionSearch(
                optNear, optFar, AIFImage, focalStack, y, x,
                maxIteretionLim=GOLDEN_SECTION_MAX_ITERATION,
                comvergenceTolerance=GOLDEN_SECTION_TOLERANCE,
            )
            # 処理フロー 5: 取得した深度を対応する画素へ格納する。
            depthMap[y, x] = depth
    # 処理フロー 6: 全画素の処理後、深度マップを返す。
    return depthMap


def makeGaussianFullKernel(
    depthMap: np.ndarray, focalStack: FocalStack, maxKernelSize: int = 17,
) -> np.ndarray:
    """各出力画素の局所Gaussian重みを、0も保持するNumPy行列へ配置する。"""
    # ===== 入力チェック開始 =====
    if depthMap is None:
        raise TypeError("depthMapにNoneは指定できません")
    if not isinstance(depthMap, np.ndarray):
        raise TypeError("depthMapはnp.ndarray型である必要があります")
    if not np.issubdtype(depthMap.dtype, np.floating):
        raise TypeError("depthMapの要素は浮動小数点型である必要があります")
    if depthMap.ndim != 2:
        raise ValueError("depthMapは(H, W)の形状である必要があります")
    if any(size < 1 for size in depthMap.shape):
        raise ValueError("depthMapの各軸は1以上である必要があります")
    if not np.all(np.isfinite(depthMap)):
        raise ValueError("depthMapの要素は有限値である必要があります")
    if np.any(depthMap <= 0.0):
        raise ValueError("depthMapの要素は0より大きい必要があります")
    if focalStack is None:
        raise TypeError("focalStackにNoneは指定できません")
    if not isinstance(focalStack, FocalStack):
        raise TypeError("focalStackはFocalStack型である必要があります")
    if not isinstance(focalStack.img, np.ndarray):
        raise TypeError("focalStack.imgはnp.ndarray型である必要があります")
    if not np.issubdtype(focalStack.img.dtype, np.floating):
        raise TypeError("focalStack.imgの要素は浮動小数点型である必要があります")
    if focalStack.img.ndim != 4:
        raise ValueError("focalStack.imgは(K, C, H, W)の形状である必要があります")
    if any(size < 1 for size in focalStack.img.shape):
        raise ValueError("focalStack.imgの各軸は1以上である必要があります")
    if not np.all(np.isfinite(focalStack.img)):
        raise ValueError("focalStack.imgの要素は有限値である必要があります")
    if np.any(focalStack.img < 0.0) or np.any(focalStack.img > 255.0):
        raise ValueError("focalStack.imgの値は0以上255以下である必要があります")
    if depthMap.shape != focalStack.img.shape[2:]:
        raise ValueError("depthMapのshapeはfocalStack.imgの(H, W)と一致する必要があります")
    for name in ("focalLength", "apertureDiameter", "pixelSize"):
        value = getattr(focalStack, name)
        if not isinstance(value, (float, np.floating)):
            raise TypeError(f"focalStack.{name}は浮動小数点スカラーである必要があります")
        if not np.isfinite(value):
            raise ValueError(f"focalStack.{name}は有限値である必要があります")
        if value <= 0.0:
            raise ValueError(f"focalStack.{name}は0より大きい必要があります")
    if not isinstance(focalStack.focusDistance, np.ndarray):
        raise TypeError("focalStack.focusDistanceはnp.ndarray型である必要があります")
    if not np.issubdtype(focalStack.focusDistance.dtype, np.floating):
        raise TypeError("focalStack.focusDistanceの要素は浮動小数点型である必要があります")
    if focalStack.focusDistance.shape != (focalStack.img.shape[0],):
        raise ValueError("focalStack.focusDistanceは画像枚数Kに一致する(K,)の形状である必要があります")
    if not np.all(np.isfinite(focalStack.focusDistance)):
        raise ValueError("focalStack.focusDistanceの要素は有限値である必要があります")
    if np.any(focalStack.focusDistance <= 0.0):
        raise ValueError("focalStack.focusDistanceの要素は0より大きい必要があります")
    if np.any(focalStack.focusDistance <= focalStack.focalLength):
        raise ValueError("focalStack.focusDistanceの要素はfocalLengthより大きい必要があります")
    if type(maxKernelSize) is not int:
        raise TypeError("maxKernelSizeはint型である必要があります")
    if maxKernelSize <= 0 or maxKernelSize % 2 == 0:
        raise ValueError("maxKernelSizeは1以上の奇数である必要があります")
    # ===== 入力チェック終了 =====

    # 処理フロー 1: depthMap・focalStackを受け取り、画像枚数と高さ・幅を取得する。
    K, _, H, W = focalStack.img.shape
    # 処理フロー 2: shape (K * H * W, H * W)の行列を0で初期化する。
    gaussianFullKernel = np.zeros((K * H * W, H * W), dtype=float)
    # 処理フロー 3: 焦点スタック画像のインデックスkを取り出す。
    for k in range(K):
        # 処理フロー 4: 各画像の画素座標(y, x)を取り出す。
        for y in range(H):
            for x in range(W):
                # 処理フロー 5: 深度・画像kの光学条件・指定サイズを渡し、局所カーネルを取得する。
                blurKernel = makeGaussianBlurKernel(
                    depthMap[y, x], focalStack.focalLength, focalStack.focusDistance[k],
                    focalStack.apertureDiameter, focalStack.pixelSize,
                    maxKernelSize=maxKernelSize,
                )
                # 処理フロー 6: 画像kと対象画素から出力行列の行番号を求める。
                fullRow = k * H * W + y * W + x
                # 処理フロー 7: 局所カーネルの中心位置を取得する。
                r = blurKernel.shape[0] // 2
                # 処理フロー 8: 相対座標v・uをそれぞれ-rからrまで取り出す。
                for v in range(-r, r + 1):
                    for u in range(-r, r + 1):
                        # 処理フロー 9: 参照するAIF画素の座標を求め、画像内外を判定する。
                        refY, refX = y + v, x + u
                        if 0 <= refY < H and 0 <= refX < W:
                            # 処理フロー 10: 画像内の列へ、反転しないカーネルの重みを配置する。
                            col = refY * W + refX
                            gaussianFullKernel[fullRow, col] = blurKernel[v + r, u + r]
                # 処理フロー 11: 境界の再正規化はせず、次の画素・画像へ進む。
    # 処理フロー 12: 全画像・全画素の配置後、カーネル行列を返す。
    return gaussianFullKernel


def calcLipschitz(gaussianFullKernel: np.ndarray, powerIterationTimes: int) -> float:
    """A.T @ Aのべき乗法で最大固有値を近似し、その2倍を返す。"""
    # ===== 入力チェック開始 =====
    if gaussianFullKernel is None:
        raise TypeError("gaussianFullKernelにNoneは指定できません")
    if not isinstance(gaussianFullKernel, np.ndarray):
        raise TypeError("gaussianFullKernelはnp.ndarray型である必要があります")
    if not np.issubdtype(gaussianFullKernel.dtype, np.floating):
        raise TypeError("gaussianFullKernelの要素は浮動小数点型である必要があります")
    if gaussianFullKernel.ndim != 2:
        raise ValueError("gaussianFullKernelは2次元配列である必要があります")
    if any(size < 1 for size in gaussianFullKernel.shape):
        raise ValueError("gaussianFullKernelの行数と列数は1以上である必要があります")
    if not np.all(np.isfinite(gaussianFullKernel)):
        raise ValueError("gaussianFullKernelの要素は有限値である必要があります")
    if np.any(gaussianFullKernel < 0.0):
        raise ValueError("gaussianFullKernelの値は0以上である必要があります")
    if powerIterationTimes is None:
        raise TypeError("powerIterationTimesにNoneは指定できません")
    if type(powerIterationTimes) is not int:
        raise TypeError("powerIterationTimesはint型である必要があります")
    if powerIterationTimes < 1:
        raise ValueError("powerIterationTimesは1以上である必要があります")
    # ===== 入力チェック終了 =====

    # 処理フロー 1: カーネル行列Aを受け取り、列数Nを取得する。
    A = gaussianFullKernel
    N = A.shape[1]
    # 非有限値は直後に例外へ変換する。極小値のアンダーフローは0として検証する。
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        # 処理フロー 2: gramMatrixを1回だけ計算し、有限性を確認する。
        gramMatrix = A.T @ A
        if not np.all(np.isfinite(gramMatrix)):
            raise ValueError("gramMatrixの要素は有限値である必要があります")
        # 処理フロー 3: 全要素1/Nの初期ベクトルvを用意する。
        v = np.ones(N, dtype=float) / N
        # 処理フロー 4: powerIterationTimes回、ベクトル更新と正規化を行う。
        for _ in range(powerIterationTimes):
            # 処理フロー 5: gramMatrix @ vでwを求め、有限性を確認する。
            w = gramMatrix @ v
            if not np.all(np.isfinite(w)):
                raise ValueError("wの要素は有限値である必要があります")
            # 処理フロー 6: 有限かつ非ゼロのL2ノルムを確認してからvを正規化する。
            wNorm = np.linalg.norm(w)
            if not np.isfinite(wNorm):
                raise ValueError("wNormは有限値である必要があります")
            if wNorm == 0.0:
                raise ValueError("wNormは0より大きい必要があります")
            v = w / wNorm
            if not np.all(np.isfinite(v)):
                raise ValueError("vの要素は有限値である必要があります")
        # 処理フロー 7: 反復後のvから最大固有値を近似し、有限性を確認する。
        maxEigenvalue = v.T @ gramMatrix @ v
        if not np.isfinite(maxEigenvalue):
            raise ValueError("maxEigenvalueは有限値である必要があります")
        # 処理フロー 8: 最大固有値の2倍をLとして求め、有限性を確認する。
        L = float(2 * maxEigenvalue)
        if not np.isfinite(L):
            raise ValueError("Lは有限値である必要があります")
    # 処理フロー 9: LをPythonのfloat値1つとして返す。
    return float(L)


def calcFISTAUpdate(y: np.ndarray, A: np.ndarray, J: np.ndarray, stepSize: float) -> np.ndarray:
    """各チャネルの勾配ステップを0〜255へ投影し、入力と独立した次の解を返す。"""
    # ===== 入力チェック開始 =====
    for name, array in (("y", y), ("A", A), ("J", J)):
        if array is None:
            raise TypeError(f"{name}にNoneは指定できません")
        if not isinstance(array, np.ndarray):
            raise TypeError(f"{name}はnp.ndarray型である必要があります")
        if not np.issubdtype(array.dtype, np.floating):
            raise TypeError(f"{name}の要素は浮動小数点型である必要があります")
        if name == "A" and array.ndim != 2:
            raise ValueError("Aは2次元配列である必要があります")
        if name != "A" and array.ndim != 3:
            raise ValueError(f"{name}はチャネル軸付きの3次元配列である必要があります")
        if any(size < 1 for size in array.shape):
            raise ValueError(f"{name}の各軸は1以上である必要があります")
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name}の要素は有限値である必要があります")
        if name != "y" and np.any(array < 0.0):
            raise ValueError(f"{name}の値は0以上である必要があります")
        if name == "J" and np.any(array > 255.0):
            raise ValueError("Jの値は255以下である必要があります")
    for name, vector in (("y", y), ("J", J)):
        if vector.shape[2] != 1:
            raise ValueError(f"{name}の末尾軸は1である必要があります")
    if y.shape[0] != J.shape[0]:
        raise ValueError("yとJのチャネル数は一致する必要があります")
    if y.shape[1] != A.shape[1]:
        raise ValueError("yの画素数とAの列数は一致する必要があります")
    if J.shape[1] != A.shape[0]:
        raise ValueError("Jの連結画素数とAの行数は一致する必要があります")
    if stepSize is None:
        raise TypeError("stepSizeにNoneは指定できません")
    if not isinstance(stepSize, (float, np.floating)):
        raise TypeError("stepSizeは浮動小数点スカラーである必要があります")
    if not np.isfinite(stepSize):
        raise ValueError("stepSizeは有限値である必要があります")
    if stepSize <= 0.0:
        raise ValueError("stepSizeは0より大きい必要があります")
    # ===== 入力チェック終了 =====

    # 処理フロー 1: チャネル数を取得し、入力とメモリを共有しない出力配列を用意する。
    C = y.shape[0]
    xNext = np.empty(y.shape, dtype=float)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        # 処理フロー 2: チャネルを1つずつ取り出し、残差から近接演算までを繰り返す。
        for c in range(C):
            # 処理フロー 3: 対象チャネルの残差を求め、有限性を確認する。
            residual = A @ y[c] - J[c]
            if not np.all(np.isfinite(residual)):
                raise ValueError("residualの要素は有限値である必要があります")
            # 処理フロー 4: 転置カーネルと残差から勾配を求め、有限性を確認する。
            gradient = 2 * A.T @ residual
            if not np.all(np.isfinite(gradient)):
                raise ValueError("gradientの要素は有限値である必要があります")
            # 処理フロー 5: 勾配ステップ後の候補を求め、投影前に有限性を確認する。
            candidate = y[c] - stepSize * gradient
            if not np.all(np.isfinite(candidate)):
                raise ValueError("candidateの要素は有限値である必要があります")
            # 処理フロー 6: 候補を0〜255へ投影し、対象チャネルの出力位置へ格納する。
            xNext[c] = np.clip(candidate, 0, 255)
    # 処理フロー 7: 全チャネルの処理後、新しい出力配列を返す。
    return xNext


def FISTA(
    J: np.ndarray, I: np.ndarray, A: np.ndarray, L: float,
    iterationTimes: int, iterationMagnification: float,
) -> tuple[np.ndarray, int]:
    """指定回数だけ加速更新し、最終解と倍率適用後の次回用回数を返す。"""
    # ===== 入力チェック開始 =====
    for name, array in (("J", J), ("I", I), ("A", A)):
        if array is None:
            raise TypeError(f"{name}にNoneは指定できません")
        if not isinstance(array, np.ndarray):
            raise TypeError(f"{name}はnp.ndarray型である必要があります")
        if not np.issubdtype(array.dtype, np.floating):
            raise TypeError(f"{name}の要素は浮動小数点型である必要があります")
        if name == "A" and array.ndim != 2:
            raise ValueError("Aは2次元配列である必要があります")
        if name != "A" and array.ndim != 3:
            raise ValueError(f"{name}はチャネル軸付きの3次元配列である必要があります")
        if any(size < 1 for size in array.shape):
            raise ValueError(f"{name}の各軸は1以上である必要があります")
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name}の要素は有限値である必要があります")
        if np.any(array < 0.0):
            raise ValueError(f"{name}の値は0以上である必要があります")
        if name != "A" and np.any(array > 255.0):
            raise ValueError(f"{name}の値は255以下である必要があります")
    for name, vector in (("J", J), ("I", I)):
        if vector.shape[2] != 1:
            raise ValueError(f"{name}の末尾軸は1である必要があります")
    if J.shape[0] != I.shape[0]:
        raise ValueError("JとIのチャネル数は一致する必要があります")
    if I.shape[1] != A.shape[1]:
        raise ValueError("Iの画素数とAの列数は一致する必要があります")
    if J.shape[1] != A.shape[0]:
        raise ValueError("Jの連結画素数とAの行数は一致する必要があります")
    for name, value in (("L", L), ("iterationMagnification", iterationMagnification)):
        if value is None:
            raise TypeError(f"{name}にNoneは指定できません")
        if not isinstance(value, (float, np.floating)):
            raise TypeError(f"{name}は浮動小数点スカラーである必要があります")
        if not np.isfinite(value):
            raise ValueError(f"{name}は有限値である必要があります")
    if L <= 0.0:
        raise ValueError("Lは0より大きい必要があります")
    if iterationTimes is None:
        raise TypeError("iterationTimesにNoneは指定できません")
    if type(iterationTimes) is not int:
        raise TypeError("iterationTimesはint型である必要があります")
    if iterationTimes < 1:
        raise ValueError("iterationTimesは1以上である必要があります")
    if iterationMagnification <= 1.0:
        raise ValueError("iterationMagnificationは1より大きい必要があります")
    # ===== 入力チェック終了 =====

    # 処理フロー 1: 入力行列・L・今回の反復回数と倍率を受け取り、サイズを取得する。
    channelCount, pixelCount, columnCount = I.shape
    # 処理フロー 2: 初期解・補助点・加速係数を用意する。
    xCurrent = I
    y = xCurrent
    t = 1.0
    with np.errstate(over="ignore", invalid="ignore", under="ignore", divide="ignore"):
        # 処理フロー 3: Lの逆数を求め、有限性を確認する。
        stepSize = np.divide(1.0, L)
        if not np.isfinite(stepSize):
            raise ValueError("stepSizeは有限値である必要があります")
        # 処理フロー 4: 今回の反復回数だけ、次の解・加速係数・補助点を更新する。
        for _ in range(iterationTimes):
            # print(f"FISTA iteration: {_ + 1}/{iterationTimes}")
            # 処理フロー 5: calcFISTAUpdate()から次の解を取得し、有限性を確認する。
            xNext = calcFISTAUpdate(y, A, J, stepSize)
            if not np.all(np.isfinite(xNext)):
                raise ValueError("xNextの要素は有限値である必要があります")
            # 処理フロー 6: 次の加速係数を計算し、有限性を確認する。
            tNext = (1 + np.sqrt(1 + 4 * t**2)) / 2
            if not np.isfinite(tNext):
                raise ValueError("tNextは有限値である必要があります")
            # 処理フロー 7: 前回の解を保持し、共通係数でチャネルごとの補助点を計算する。
            yNext = np.empty((channelCount, pixelCount, 1), dtype=float)
            for c in range(channelCount):
                yNext[c] = xNext[c] + ((t - 1) / tNext) * (xNext[c] - xCurrent[c])
            if not np.all(np.isfinite(yNext)):
                raise ValueError("yNextの要素は有限値である必要があります")
            # 処理フロー 8: 解・補助点・加速係数を次の状態へ更新する。
            xCurrent = xNext
            y = yNext
            t = tNext
        # 処理フロー 9: 倍率を1度適用し、有限性を確認してから切り捨てで整数化する。
        try:
            nextIterationValue = iterationTimes * iterationMagnification
        except OverflowError:
            raise ValueError("反復回数と倍率の積は有限値である必要があります") from None
        if not np.isfinite(nextIterationValue):
            raise ValueError("反復回数と倍率の積は有限値である必要があります")
        nextIterationTimes = int(np.floor(nextIterationValue))
    # 処理フロー 10: 最後の解と次回用反復回数を、この順の2つで返す。
    return xCurrent, nextIterationTimes


def optimizeAIFImage(
    gaussianFullKernel: np.ndarray,
    focalStack: FocalStack,
    AIFImage: np.ndarray,
    iterationTimes: int,
) -> tuple[np.ndarray, int]:
    """全チャネルの列ベクトルをFISTA()へ1回渡し、更新画像と次回用回数を返す。"""
    # ===== 入力チェック開始 =====
    if focalStack is None:
        raise TypeError("focalStackにNoneは指定できません")
    if not isinstance(focalStack, FocalStack):
        raise TypeError("focalStackはFocalStack型である必要があります")
    for name, array, dimensions, shape in (
        ("gaussianFullKernel", gaussianFullKernel, 2, "(KHW, HW)"),
        ("AIFImage", AIFImage, 3, "(C, H, W)"),
        ("focalStack.img", focalStack.img, 4, "(K, C, H, W)"),
        ("focalStack.allImg", focalStack.allImg, 2, "(C, KHW)"),
    ):
        if array is None:
            raise TypeError(f"{name}にNoneは指定できません")
        if not isinstance(array, np.ndarray):
            raise TypeError(f"{name}はnp.ndarray型である必要があります")
        if not np.issubdtype(array.dtype, np.floating):
            raise TypeError(f"{name}の要素は浮動小数点型である必要があります")
        if array.ndim != dimensions:
            raise ValueError(f"{name}は{shape}の形状である必要があります")
        if any(size < 1 for size in array.shape):
            raise ValueError(f"{name}の各軸は1以上である必要があります")
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name}の要素は有限値である必要があります")
        if np.any(array < 0.0):
            raise ValueError(f"{name}の値は0以上である必要があります")
        if name != "gaussianFullKernel" and np.any(array > 255.0):
            raise ValueError(f"{name}の値は255以下である必要があります")
    k, c, h, w = focalStack.img.shape
    if AIFImage.shape != (c, h, w):
        raise ValueError("AIFImageのshapeはfocalStack.imgの(C, H, W)と一致する必要があります")
    if gaussianFullKernel.shape != (k * h * w, h * w):
        raise ValueError("gaussianFullKernelは画像サイズに対応する(KHW, HW)の形状である必要があります")
    if focalStack.allImg.shape != (c, k * h * w):
        raise ValueError("focalStack.allImgは画像サイズに対応する(C, KHW)の形状である必要があります")
    for name in ("focalLength", "apertureDiameter", "pixelSize"):
        value = getattr(focalStack, name)
        if not isinstance(value, float):
            raise TypeError(f"focalStack.{name}はfloat型である必要があります")
        if not value > 0.0:
            raise ValueError(f"focalStack.{name}は0より大きい必要があります")
    if not isinstance(focalStack.focusDistance, np.ndarray):
        raise TypeError("focalStack.focusDistanceはnp.ndarray型である必要があります")
    if not np.issubdtype(focalStack.focusDistance.dtype, np.floating):
        raise TypeError("focalStack.focusDistanceの要素は浮動小数点型である必要があります")
    if focalStack.focusDistance.shape != (k,):
        raise ValueError("focalStack.focusDistanceは画像枚数Kに一致する(K,)の形状である必要があります")
    if not np.all(focalStack.focusDistance > 0.0):
        raise ValueError("focalStack.focusDistanceの要素は0より大きい必要があります")
    # ===== 入力チェック終了 =====

    # 処理フロー 1: focalStack.img.shapeからK、C、H、Wを取得する。
    K, C, H, W = focalStack.img.shape
    # 処理フロー 2: 引数のgaussianFullKernelを内部行列Aとして使用する。
    A = gaussianFullKernel
    # 処理フロー 3: Jを(C, KHW, 1)、Iを(C, HW, 1)のチャネル軸付き列ベクトルへ変形する。
    J = focalStack.allImg.reshape(C, K * H * W, 1)
    I = AIFImage.reshape(C, H * W, 1)
    # 処理フロー 4: calcLipschitz()へAと反復回数を渡し、Lを取得する。
    L = calcLipschitz(A, POWER_ITERATION_TIMES)
    # 処理フロー 5: FISTA()を1回呼び出し、全チャネルの更新結果と次回用回数を受け取る。
    updatedI, nextIterationTimes = FISTA(J, I, A, L, iterationTimes, FISTA_ITERATION_MAGNIFICATION)
    # 処理フロー 6: 更新結果を(C, H, W)へ復元し、追加の倍率適用・クリッピングなしで返す。
    updatedAIFImage = updatedI.reshape(C, H, W)
    return updatedAIFImage, nextIterationTimes


def calcMSE(blurStack: np.ndarray, allImg: np.ndarray) -> float:
    """同じshapeの内部行列について、全要素の平均二乗誤差を返す。"""
    # ===== 入力チェック開始 =====
    for name, array in (("blurStack", blurStack), ("allImg", allImg)):
        if array is None:
            raise TypeError(f"{name}にNoneは指定できません")
        if not isinstance(array, np.ndarray):
            raise TypeError(f"{name}はnp.ndarray型である必要があります")
        if not np.issubdtype(array.dtype, np.floating):
            raise TypeError(f"{name}の要素は浮動小数点型である必要があります")
        if array.ndim != 2:
            raise ValueError(f"{name}は(C, N)の形状である必要があります")
        if any(size == 0 for size in array.shape):
            raise ValueError("チャネル数と連結画素数はともに1以上である必要があります")
    if blurStack.shape != allImg.shape:
        raise ValueError("blurStackとallImgのshapeは一致する必要があります")
    for name, array in (("blurStack", blurStack), ("allImg", allImg)):
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name}の要素は有限値である必要があります")
    for name, array in (("blurStack", blurStack), ("allImg", allImg)):
        if np.any(array < 0) or np.any(array > 255):
            raise ValueError(f"{name}の値は0以上255以下である必要があります")
    # ===== 入力チェック終了 =====

    # 処理フロー 1: 検証済みのblurStack.sizeから全要素数elementCountを取得する。
    elementCount = blurStack.size
    # 処理フロー 2: errorMat = blurStack - allImgを計算する。
    errorMat = blurStack - allImg
    # 処理フロー 3: errorMatの各要素を二乗し、squaredErrorを作成する。
    squaredError = errorMat ** 2
    # 処理フロー 4: squaredErrorの全要素を合計する。
    totalError = np.sum(squaredError)
    # 処理フロー 5: 合計値をelementCountで割り、MSEを求める。
    MSE = totalError / elementCount
    # 処理フロー 6: MSEをPythonのfloat型で返す。
    return float(MSE)


def alternatingMinimization(
    initialAIFImage: np.ndarray,
    focalStack: FocalStack,
) -> tuple[np.ndarray, np.ndarray]:
    """深度・AIF更新とボケ生成を反復し、MSE閾値または反復上限で終了する。"""
    # ===== 入力チェック開始 =====
    if initialAIFImage is None:
        raise TypeError("initialAIFImageにNoneは指定できません")
    if not isinstance(initialAIFImage, np.ndarray):
        raise TypeError("initialAIFImageはnp.ndarray型である必要があります")
    if not np.issubdtype(initialAIFImage.dtype, np.floating):
        raise TypeError("initialAIFImageの要素は浮動小数点型である必要があります")
    if initialAIFImage.ndim != 3:
        raise ValueError("initialAIFImageは(C, H, W)の形状である必要があります")
    if any(size < 1 for size in initialAIFImage.shape):
        raise ValueError("initialAIFImageの各軸は1以上である必要があります")
    if not np.all(np.isfinite(initialAIFImage)):
        raise ValueError("initialAIFImageの要素は有限値である必要があります")
    if not np.all((initialAIFImage >= 0.0) & (initialAIFImage <= 255.0)):
        raise ValueError("initialAIFImageの値は0以上255以下である必要があります")
    if focalStack is None:
        raise TypeError("focalStackにNoneは指定できません")
    if not isinstance(focalStack, FocalStack):
        raise TypeError("focalStackはFocalStack型である必要があります")
    if not isinstance(focalStack.img, np.ndarray):
        raise TypeError("focalStack.imgはnp.ndarray型である必要があります")
    if not np.issubdtype(focalStack.img.dtype, np.floating):
        raise TypeError("focalStack.imgの要素は浮動小数点型である必要があります")
    if focalStack.img.ndim != 4:
        raise ValueError("focalStack.imgは(K, C, H, W)の形状である必要があります")
    if any(size < 1 for size in focalStack.img.shape):
        raise ValueError("focalStack.imgの各軸は1以上である必要があります")
    if not np.all(np.isfinite(focalStack.img)):
        raise ValueError("focalStack.imgの要素は有限値である必要があります")
    if not np.all((focalStack.img >= 0.0) & (focalStack.img <= 255.0)):
        raise ValueError("focalStack.imgの値は0以上255以下である必要があります")
    if initialAIFImage.shape != focalStack.img.shape[1:]:
        raise ValueError("initialAIFImageのshapeはfocalStack.imgの(C, H, W)と一致する必要があります")
    if not isinstance(focalStack.allImg, np.ndarray):
        raise TypeError("focalStack.allImgはnp.ndarray型である必要があります")
    if not np.issubdtype(focalStack.allImg.dtype, np.floating):
        raise TypeError("focalStack.allImgの要素は浮動小数点型である必要があります")
    k, c, h, w = focalStack.img.shape
    if focalStack.allImg.shape != (c, k * h * w):
        raise ValueError("focalStack.allImgは(C, KHW)の形状である必要があります")
    if not np.all(np.isfinite(focalStack.allImg)):
        raise ValueError("focalStack.allImgの要素は有限値である必要があります")
    if not np.all((focalStack.allImg >= 0.0) & (focalStack.allImg <= 255.0)):
        raise ValueError("focalStack.allImgの値は0以上255以下である必要があります")
    # ===== 入力チェック終了 =====

    # 処理フロー 1: 初期AIF画像を代入し、焦点スタックからK、C、H、Wを取得する。
    AIFImage = initialAIFImage
    imageCount, channelCount, imageHeight, imageWidth = focalStack.img.shape
    # 処理フロー 2: `J`にshape `(C, KHW)`の`focalStack.allImg`を代入し、`iterationTimes = FISTA_INITIAL_ITERATION_TIMES`として初回のFISTA反復回数を1度だけ初期化する。
    J = focalStack.allImg
    iterationTimes = FISTA_INITIAL_ITERATION_TIMES
    # 処理フロー 3: 処理フロー4から8を最大EPOCH回繰り返す。
    for _ in range(EPOCH):
        # print(f"Now epoch: {_ + 1}/{EPOCH}")
        # 処理フロー 4: optimizeDepthMap()から更新した深度マップを取得する。
        depthMap = optimizeDepthMap(AIFImage, focalStack)
        # 処理フロー 5: makeGaussianFullKernel()を呼び出し、カーネル行列を取得する。
        gaussianFullKernel = makeGaussianFullKernel(depthMap, focalStack)
        # 処理フロー 6: optimizeAIFImage()から更新画像と次回用回数を受け取り、次の周回へ保持する。
        AIFImage, iterationTimes = optimizeAIFImage(gaussianFullKernel, focalStack, AIFImage, iterationTimes)
        # 処理フロー 7-1: AIF画像を平坦化し、元の向きのカーネルとblurStackを用意する。
        I = AIFImage.reshape(channelCount, imageHeight * imageWidth)
        A = gaussianFullKernel
        blurStack = np.empty((channelCount, imageCount * imageHeight * imageWidth), dtype=float)
        # 処理フロー 7-2: 各チャネルのA @ I[c]を対応するblurStack[c]へ格納する。
        for c in range(channelCount):
            blurStack[c] = A @ I[c]
        # 処理フロー 8: calcMSE()の戻り値がGOAL_MSE以下なら反復を終了する。
        MSE = calcMSE(blurStack, J)
        if MSE <= GOAL_MSE:
            break
    # 処理フロー 9: 最後に取得した深度マップとAIF画像をこの順で返す。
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
