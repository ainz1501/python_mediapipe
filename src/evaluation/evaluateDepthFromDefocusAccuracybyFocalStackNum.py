"""焦点スタックの使用枚数ごとに深度マップとAIF画像を保存する。"""

import json
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image

# resolve()で絶対パスにし、parents[0]=evaluation、[1]=src、[2]=プロジェクト直下を取得する。
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# スクリプトを直接実行した場合もsrc.modulesをimportできるよう、モジュール検索先へ追加する。
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.modules.depthFromDefocus import FocalStack, depthFromDefocus

# 生成した.soの保存先を検索パスへ追加する。
module_dir = Path(
    "/Users/tokudataichi/VScode_projects/python_mediapipe/src/convertC++"
)
sys.path.insert(0, str(module_dir))

import dfd_cpp

DATASET_NAME = "focusRange_1.00-1.40m_step_0.10m"


def getEvaluationPaths() -> tuple[Path, Path]:
    """処理フロー1のパスを返す。ディレクトリは作成しない。"""
    inputDirectory = PROJECT_ROOT / "data/inputs/focalStacks" / DATASET_NAME
    outputDirectory = (
        PROJECT_ROOT / "data/outputs/evaluation"
        / "evaluateDepthFromDefocusAccuracybyFocalStackNum" / DATASET_NAME
    )
    return inputDirectory, outputDirectory


def validateImageFileNames(fileNames: list[str]) -> list[str]:
    """処理フロー2の命名規則と連番を検証し、画像名を番号順に返す。"""
    # ===== 入力チェック開始 =====
    if not isinstance(fileNames, list) or any(not isinstance(name, str) for name in fileNames):
        raise TypeError("ファイル名は文字列のリストで指定してください")
    imageFileNames = []
    for name in fileNames:
        if name == "params.json":
            continue
        if re.fullmatch(r"IMG_[0-9]{4}\.(?:jpg|JPG)", name) is None:
            raise ValueError(f"命名規則外のファイルがあります: {name}")
        imageFileNames.append(name)
    if len(imageFileNames) < 2:
        raise ValueError("焦点スタック画像は2枚以上必要です")
    imageFileNames.sort(key=lambda name: int(name[4:8]))
    imageNumbers = [int(name[4:8]) for name in imageFileNames]
    if imageNumbers != list(range(1, len(imageFileNames) + 1)):
        raise ValueError("画像名はIMG_0001.jpgからの欠番・重複のない連番にしてください")
    # ===== 入力チェック終了 =====
    return imageFileNames


def loadImages(inputDirectory: Path, imageFileNames: list[str]) -> np.ndarray:
    """RGBへ統一し、画像番号順の(N,H,W,3)へまとめる。"""
    # ===== 入力チェック開始 =====
    if not isinstance(inputDirectory, Path):
        raise TypeError("inputDirectoryはPathにしてください")
    imageFileNames = validateImageFileNames(imageFileNames)
    # ===== 入力チェック終了 =====
    # 処理フロー 3: 画像をすべて読み込み、各画像の色順をRGBへ変換する
    rgbImages = []
    for name in imageFileNames:
        with Image.open(inputDirectory / name) as image:
            rgbImages.append(np.asarray(image.convert("RGB")))
    # 処理フロー 4: (N, H, W, 3)の配列imagesへまとめる
    if len({image.shape for image in rgbImages}) != 1:
        raise ValueError("全画像の高さ・幅・チャネル数を揃えてください")
    return np.stack(rgbImages)


def loadParameters(paramsPath: Path) -> dict:
    """処理フロー5のJSON辞書を読み込む。"""
    # ===== 入力チェック開始 =====
    if not isinstance(paramsPath, Path):
        raise TypeError("paramsPathはPathにしてください")
    # ===== 入力チェック終了 =====
    with paramsPath.open(encoding="utf-8") as stream:
        params = json.load(stream)
    if not isinstance(params, dict):
        raise TypeError("params.jsonのルートは辞書にしてください")
    return params


def makeFullFocalStack(images: np.ndarray, params: dict) -> FocalStack:
    """軸順と型を変換し、全画像を保持するFocalStackを作成する。"""
    # ===== 入力チェック開始 =====
    if not isinstance(images, np.ndarray):
        raise TypeError("imagesはNumPy配列にしてください")
    if not np.issubdtype(images.dtype, np.number) or np.iscomplexobj(images):
        raise TypeError("imagesの要素は実数にしてください")
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError("imagesのshapeは(N, H, W, 3)にしてください")
    if images.shape[0] < 2 or any(size < 1 for size in images.shape[1:]):
        raise ValueError("画像は2枚以上、高さ・幅は1以上にしてください")
    if not np.all(np.isfinite(images)) or np.any(images < 0) or np.any(images > 255):
        raise ValueError("画像値は有限かつ0以上255以下にしてください")
    if not isinstance(params, dict):
        raise TypeError("paramsは辞書にしてください")
    for name in ("focalLength", "focusDistance", "apertureDiameter", "pixelSize"):
        if name not in params:
            raise ValueError(f"paramsに{name}がありません")
    for name in ("focalLength", "apertureDiameter", "pixelSize"):
        if not isinstance(params[name], float):
            raise TypeError(f"{name}はfloatにしてください")
        if not np.isfinite(params[name]) or params[name] <= 0:
            raise ValueError(f"{name}は有限かつ0より大きい値にしてください")
    try:
        rawFocusDistance = np.asarray(params["focusDistance"])
    except ValueError as error:
        raise ValueError("focusDistanceは画像枚数と同じ長さの1次元配列にしてください") from error
    if not np.issubdtype(rawFocusDistance.dtype, np.number) or np.iscomplexobj(rawFocusDistance):
        raise TypeError("focusDistanceの要素は実数にしてください")
    if rawFocusDistance.shape != (images.shape[0],):
        raise ValueError("focusDistanceは画像枚数と同じ長さの1次元配列にしてください")
    if not np.all(np.isfinite(rawFocusDistance)) or np.any(rawFocusDistance <= 0):
        raise ValueError("focusDistanceは有限かつ0より大きい値にしてください")
    # ===== 入力チェック終了 =====

    # 処理フロー 6: transpose()として(N, 3, H, W)のfloat配列へ変換する。
    img = np.transpose(images, (0, 3, 1, 2)).astype(float)
    # 処理フロー 7: focusDistanceもfloat要素のNumPy配列へ変換する
    focusDistance = np.asarray(params["focusDistance"], dtype=float)
    # 処理フロー 8: 共通の光学パラメータとともにFocalStack()へ渡してfullFocalStackを作成する。
    return FocalStack(
        img, params["focalLength"], focusDistance.copy(),
        params["apertureDiameter"], params["pixelSize"],
    )


def selectFocalStack(fullFocalStack: FocalStack, K: int) -> FocalStack:
    """処理フロー11: 画像と合焦距離の先頭K要素から新しいスタックを作成する。"""
    # ===== 入力チェック開始 =====
    if not isinstance(fullFocalStack, FocalStack):
        raise TypeError("fullFocalStackはFocalStackにしてください")
    if type(K) is not int:
        raise TypeError("Kはintにしてください")
    if K < 2 or K > fullFocalStack.img.shape[0]:
        raise ValueError("Kは2以上、全画像枚数以下にしてください")
    # ===== 入力チェック終了 =====
    return FocalStack(
        fullFocalStack.img[:K].copy(), fullFocalStack.focalLength,
        fullFocalStack.focusDistance[:K].copy(),
        fullFocalStack.apertureDiameter, fullFocalStack.pixelSize,
    )


def getOutputPaths(outputDirectory: Path, K: int) -> tuple[Path, Path]:
    """処理フロー13: 現在のKに対応するCSV・PNGの保存予定パスを返す。"""
    # ===== 入力チェック開始 =====
    if not isinstance(outputDirectory, Path):
        raise TypeError("outputDirectoryはPathにしてください")
    if type(K) is not int:
        raise TypeError("Kはintにしてください")
    if K < 2:
        raise ValueError("Kは2以上にしてください")
    # ===== 入力チェック終了 =====
    return outputDirectory / f"depthMap_K{K:04d}.csv", outputDirectory / f"AIFImage_K{K:04d}.png"


def preparePNGImage(AIFImage: np.ndarray) -> np.ndarray:
    """処理フロー15の転置とuint8変換のみを行う。画像は保存しない。"""
    # ===== 入力チェック開始 =====
    if not isinstance(AIFImage, np.ndarray) or not np.issubdtype(AIFImage.dtype, np.floating):
        raise TypeError("AIFImageはfloat要素のNumPy配列にしてください")
    if AIFImage.ndim != 3 or AIFImage.shape[0] != 3 or any(size < 1 for size in AIFImage.shape):
        raise ValueError("AIFImageのshapeは(3, H, W)、高さ・幅は1以上にしてください")
    if not np.all(np.isfinite(AIFImage)) or np.any(AIFImage < 0) or np.any(AIFImage > 255):
        raise ValueError("AIFImageは有限かつ0以上255以下にしてください")
    # ===== 入力チェック終了 =====
    # (3, H, W)のfloat配列を(H, W, 3)のuint8配列へ変換
    return np.transpose(AIFImage, (1, 2, 0)).astype(np.uint8)


def iterEstimates(fullFocalStack: FocalStack, outputDirectory: Path):
    """各Kの実推定結果と保存予定パスを順次返す。書き込みは行わない。"""
    # ===== 入力チェック開始 =====
    if not isinstance(outputDirectory, Path):
        raise TypeError("outputDirectoryはPathにしてください")
    if not isinstance(fullFocalStack, FocalStack):
        raise TypeError("fullFocalStackはFocalStackにしてください")
    if fullFocalStack.img.shape[0] < 2:
        raise ValueError("焦点スタック画像は2枚以上必要です")
    # ===== 入力チェック終了 =====
    # 処理フロー 9: fullFocalStack.imgからN・C・H・Wを取得する。
    N, C, H, W = fullFocalStack.img.shape
    # 処理フロー 10: for文でKを2からNまで1ずつ増やし、処理フロー11から15を繰り返す。
    for K in range(2, N + 1):
        print(f"試行 {K - 1}/{N - 1}: K={K}, C={C}, H={H}, W={W}")
        # 処理フロー 11: 先頭K枚と合焦距離の先頭K要素からselectedFocalStackを作成する。
        selectedFocalStack = selectFocalStack(fullFocalStack, K)
        # 処理フロー 12: depthMap, AIFImage = depthFromDefocus(selectedFocalStack)を呼び出す。
        depthMap, AIFImage = depthFromDefocus(selectedFocalStack)
        # 処理フロー 13: 現在のKからCSV・PNGの保存先パスを作成する。depthMap_K0002.csv, AIFImage_K0002.png など
        depthMapPath, AIFImagePath = getOutputPaths(outputDirectory, K)
        yield K, depthMap, AIFImage, depthMapPath, AIFImagePath


def evaluateDepthFromDefocusAccuracybyFocalStackNum() -> None:
    """仕様で指定されたデータセットを評価する。エラー時は即座に中止する。"""
    # 処理フロー 1: 使用焦点スタック名、入力・出力ディレクトリを取得し、出力先を作成する。
    inputDirectory, outputDirectory = getEvaluationPaths()
    outputDirectory.mkdir(parents=True, exist_ok=True)
    # 処理フロー 2: 全画像の名前を番号順に取得し、連番と追加ファイルの有無を確認する。
    entries = list(inputDirectory.iterdir())
    if any(not entry.is_file() for entry in entries): # entryがディレクトリ（フォルダ）を指す場合にエラー
        raise ValueError("入力ディレクトリには画像とparams.json以外を置かないでください")
    imageFileNames = validateImageFileNames([entry.name for entry in entries])
    # 処理フロー 3-4: 画像をRGBへ変換し、(N, H, W, 3)へまとめる。
    images = loadImages(inputDirectory, imageFileNames)
    # 処理フロー 5: params.jsonを辞書paramsとして読み込む。
    params = loadParameters(inputDirectory / "params.json")
    # 処理フロー 6-8: 軸順・float型を変換し、fullFocalStackを作成する。
    fullFocalStack = makeFullFocalStack(images, params)
    # 処理フロー 9-13: K=2からNまで順に推定し、現在の保存先パスを取得する。
    for K, depthMap, AIFImage, depthMapPath, AIFImagePath in iterEstimates(fullFocalStack, outputDirectory):
        # 処理フロー 14: ヘッダー・行番号なし、既定書式のカンマ区切りで深度を保存する。
        np.savetxt(depthMapPath, depthMap, delimiter=",")
        # 処理フロー 15: RGBの(H, W, 3)・uint8配列へ変換し、PNG形式で保存する。
        pngImage = preparePNGImage(AIFImage)
        Image.fromarray(pngImage).save(AIFImagePath, format="PNG")
        print(f"保存完了: K={K}\n  {depthMapPath}\n  {AIFImagePath}")
    # 処理フロー 16: 全Kについて2種類の出力を保存した後、処理を終了する。


if __name__ == "__main__":
    evaluateDepthFromDefocusAccuracybyFocalStackNum()

