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


def _validateFocalStackValues(
    img: np.ndarray,
    focalLength: float,
    focusDistance: np.ndarray,
    apertureDiameter: float,
    pixelSize: float,
    imageHeight: int,
    imageWidth: int,
) -> None:
    # ===== 入力チェック開始 =====
    if img.ndim != 4:
        raise ValueError("img must have shape (K, C, H, W)")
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
    if imageHeight <= 0:
        raise ValueError("imageHeight must be greater than 0")
    if imageWidth <= 0:
        raise ValueError("imageWidth must be greater than 0")
    if imageHeight != img.shape[2]:
        raise ValueError("imageHeight must match img.shape[2]")
    if imageWidth != img.shape[3]:
        raise ValueError("imageWidth must match img.shape[3]")
    # ===== 入力チェック終了 =====


class FocalStack:
    def __init__(
        self,
        img: np.ndarray,
        focalLength: float,
        focusDistance: np.ndarray,
        apertureDiameter: float,
        pixelSize: float,
        imageHeight: int,
        imageWidth: int,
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
        if not isinstance(imageHeight, int):
            raise TypeError("imageHeight must be int")
        if not isinstance(imageWidth, int):
            raise TypeError("imageWidth must be int")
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
            imageHeight,
            imageWidth,
        )
        # ===== 入力チェック終了 =====

        # 処理フロー 8: 対応するインスタンスプロパティに入力値を保存する。
        self.img = img
        self.focalLength = focalLength
        self.focusDistance = focusDistance
        self.apertureDiameter = apertureDiameter
        self.pixelSize = pixelSize
        self.imageHeight = imageHeight
        self.imageWidth = imageWidth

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


def initAIFImage(focalStack: FocalStack) -> np.ndarray:
    """Return a placeholder AIF image averaged across the focal stack."""
    return np.mean(focalStack.img, axis=0)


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
        focalStack.imageHeight,
        focalStack.imageWidth,
    )

    initialAIFImage = initAIFImage(focalStack)
    depthMap, AIFImage = alternatingMinimization(initialAIFImage, focalStack)
    return depthMap, AIFImage
