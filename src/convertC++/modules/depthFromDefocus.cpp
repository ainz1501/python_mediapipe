#include "depthFromDefocus.hpp"

#include <iostream>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <iterator>
#include <opencv2/core/persistence.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/core/utility.hpp>
#include <filesystem>
#include <cctype>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace DfD {

Eigen::MatrixXd _makeGaussianWeight(double mu) {
    // ユーザー指定により入力チェックは行わない。

    // 処理フロー 1: ceil(2 * mu)を整数へ変換してpatchRadiusを求め、patchSizeを計算する。
    const Eigen::Index patchRadius = static_cast<Eigen::Index>(std::ceil(2.0 * mu));
    const Eigen::Index patchSize = 2 * patchRadius + 1;

    // 処理フロー 2: -patchRadius以上patchRadius以下の整数を並べた1次元座標を作成する。
    Eigen::VectorXd coordinates(patchSize);
    for (Eigen::Index index = 0; index < patchSize; ++index) {
        coordinates(index) = static_cast<double>(index - patchRadius);
    }

    // 処理フロー 3: 水平方向と垂直方向の座標からshape (patchSize, patchSize)の座標行列を作成する。
    const Eigen::MatrixXd coordinateX = coordinates.transpose().replicate(patchSize, 1);
    const Eigen::MatrixXd coordinateY = coordinates.replicate(1, patchSize);


    // 処理フロー 4: 正規化係数を省いたGaussian関数を全座標について計算し、正規化前の重みを作成する。
    // 先にmuで割り、極小muの二乗が0へ丸まることによる0除算を避ける。
    const Eigen::ArrayXXd scaledX = coordinateX.array() / mu;
    const Eigen::ArrayXXd scaledY = coordinateY.array() / mu;
    const Eigen::MatrixXd weights =
        (-0.5 * (scaledX.square() + scaledY.square())).exp().matrix();
    // 処理フロー 5: 正規化前の重みの全要素を合計し、重みの総和を求める。
    const double totalWeight = weights.sum();

    // 処理フロー 6: 正規化前の重みの各要素を総和で割り、gaussianWeightを作成する。
    Eigen::MatrixXd gaussianWeight = weights / totalWeight;

    // 処理フロー 7: shape (patchSize, patchSize)のgaussianWeightを返す。
    return gaussianWeight;
}

std::pair<Eigen::MatrixXd, Eigen::MatrixXd> 
_calcGaussianWeightedSharpness(const Eigen::MatrixXd& pixelGradientStrength, double mu) {
    // 前回のC++変換方針に合わせ、入力チェックは行わない。

    // 処理フロー 1: _makeGaussianWeight(mu)へmuのみを渡し、shape (patchSize, patchSize)のgaussianWeightを取得する。
    Eigen::MatrixXd gaussianWeight = _makeGaussianWeight(mu);
    const Eigen::Index patchRadius = (gaussianWeight.rows() - 1) / 2;
    const Eigen::Index imageHeight = pixelGradientStrength.rows();
    const Eigen::Index imageWidth = pixelGradientStrength.cols();
    Eigen::MatrixXd sharpness(imageHeight, imageWidth);

    // 処理フロー 2: pixelGradientStrengthの各画素をfor文で取り出す。
    for (Eigen::Index y = 0; y < imageHeight; ++y) {
        for (Eigen::Index x = 0; x < imageWidth; ++x) {
            double total = 0.0;

            // 処理フロー 3: 画素を中心とする局所パッチについて、Gaussian重みの各相対座標をfor文で取り出す。
            for (Eigen::Index v = -patchRadius; v <= patchRadius; ++v) {
                for (Eigen::Index u = -patchRadius; u <= patchRadius; ++u) {
                    const Eigen::Index referenceY = y + v;
                    const Eigen::Index referenceX = x + u;

                    // 処理フロー 4: 参照座標がpixelGradientStrengthの範囲内か判定する。
                    const bool inside =
                        0 <= referenceY && referenceY < imageHeight &&
                        0 <= referenceX && referenceX < imageWidth;

                    // 処理フロー 5: 範囲内の場合は指数変換済み勾配値へ対応するGaussian重みを掛け、範囲外の場合は0へGaussian重みを掛ける。
                    const double value = inside
                        ? pixelGradientStrength(referenceY, referenceX)
                        : 0.0;
                    const double weight = gaussianWeight(
                        v + patchRadius, u + patchRadius);
                    total += value * weight;
                }
            }

            // 処理フロー 6: 全ての積を合計し、同じ画素位置のsharpnessへ格納する。
            sharpness(y, x) = total;
        }
    }

    // 処理フロー 7: 全画素の処理後、sharpness、gaussianWeightの順で返す。
    return {std::move(sharpness), std::move(gaussianWeight)};
}

std::tuple<Eigen::MatrixXd, Eigen::MatrixXd, Eigen::Tensor<double, 3>,
           Eigen::Tensor<double, 3>, Eigen::Tensor<double, 3>>
_calcPixelGradientStrength(const Eigen::Tensor<double, 3>& normalizedImage) {
    // これまでのC++変換方針に合わせ、入力チェックは行わない。

    // 処理フロー 1: 水平勾配用の3×3 SobelカーネルK_xを作成する。
    const double kernelX[3][3] = {
        {-1.0, 0.0, 1.0}, {-2.0, 0.0, 2.0}, {-1.0, 0.0, 1.0}
    };
    // 処理フロー 2: 垂直勾配用の3×3 SobelカーネルK_yを作成する。
    const double kernelY[3][3] = {
        {-1.0, -2.0, -1.0}, {0.0, 0.0, 0.0}, {1.0, 2.0, 1.0}
    };
    const Eigen::Index channelCount = normalizedImage.dimension(0);
    const Eigen::Index imageHeight = normalizedImage.dimension(1);
    const Eigen::Index imageWidth = normalizedImage.dimension(2);
    Eigen::Tensor<double, 3> gradientX(channelCount, imageHeight, imageWidth);
    Eigen::Tensor<double, 3> gradientY(channelCount, imageHeight, imageWidth);
    Eigen::Tensor<double, 3> channelGradientStrength(channelCount, imageHeight, imageWidth);

    // 処理フロー 3: normalizedImageの先頭の軸から各チャネルをfor文で取り出す。
    for (Eigen::Index c = 0; c < channelCount; ++c) {
        // 処理フロー 4: 取り出したチャネルの各画素について、3×3カーネルの各相対座標をfor文で取り出す。
        for (Eigen::Index y = 0; y < imageHeight; ++y) {
            for (Eigen::Index x = 0; x < imageWidth; ++x) {
                double horizontal = 0.0;
                double vertical = 0.0;
                for (Eigen::Index v = -1; v <= 1; ++v) {
                    for (Eigen::Index u = -1; u <= 1; ++u) {
                        const Eigen::Index referenceY = y + v;
                        const Eigen::Index referenceX = x + u;
                        // 処理フロー 5: 参照座標が画像範囲内か判定する。
                        const bool inside =
                            0 <= referenceY && referenceY < imageHeight &&
                            0 <= referenceX && referenceX < imageWidth;
                        // 処理フロー 6: 範囲内の場合は画素値へK_xとK_yの対応する係数を掛け、範囲外の場合は0へ各係数を掛ける。
                        const double value = inside
                            ? normalizedImage(c, referenceY, referenceX) : 0.0;
                        horizontal += kernelX[v + 1][u + 1] * value;
                        vertical += kernelY[v + 1][u + 1] * value;
                    }
                }
                // 処理フロー 7: 各積の総和を水平勾配G_xと垂直勾配G_yへ格納する。
                gradientX(c, y, x) = horizontal;
                gradientY(c, y, x) = vertical;
            }
        }
    }

    // 処理フロー 8: G_xとG_yから各チャネルの勾配強度を計算する。
    for (Eigen::Index c = 0; c < channelCount; ++c) {
        for (Eigen::Index y = 0; y < imageHeight; ++y) {
            for (Eigen::Index x = 0; x < imageWidth; ++x) {
                const double gx = gradientX(c, y, x);
                const double gy = gradientY(c, y, x);
                channelGradientStrength(c, y, x) = std::sqrt(gx * gx + gy * gy);
            }
        }
    }

    // 処理フロー 9: 全チャネルの処理後、チャネル方向のL2ノルムを計算する。
    Eigen::MatrixXd S(imageHeight, imageWidth);
    for (Eigen::Index y = 0; y < imageHeight; ++y) {
        for (Eigen::Index x = 0; x < imageWidth; ++x) {
            double squaredSum = 0.0;
            for (Eigen::Index c = 0; c < channelCount; ++c) {
                const double strength = channelGradientStrength(c, y, x);
                squaredSum += strength * strength;
            }
            S(y, x) = std::sqrt(squaredSum);
        }
    }

    // 処理フロー 10: 統合した勾配強度Sからexp(-S)を計算し、shape (H, W)のpixelGradientStrengthへ格納する。
    Eigen::MatrixXd pixelGradientStrength = (-S.array()).exp().matrix();

    // 処理フロー 11: pixelGradientStrength、S、チャネルごとの勾配強度、水平勾配、垂直勾配をこの順に返す。
    return {std::move(pixelGradientStrength), std::move(S),
            std::move(channelGradientStrength), std::move(gradientX), std::move(gradientY)};
}

// C++版は入力チェックを省略し、初期化処理フロー1〜6の条件は呼び出し側が保証する。
// 処理フロー 7: 対応するインスタンスプロパティに入力値を保存する。
FocalStack::FocalStack(const Eigen::Tensor<double, 4>& img, double focalLength, const Eigen::VectorXd& focusDistance, double apertureDiameter, double pixelSize)
    : img(img),
      focalLength(focalLength),
      focusDistance(focusDistance),
      apertureDiameter(apertureDiameter),
      pixelSize(pixelSize) {
    // 処理フロー 8: imgのshapeから高さと幅を保存する。
    imageHeight = this->img.dimension(2);
    imageWidth = this->img.dimension(3);

    // 処理フロー 9: allImgへmakeAllImage()メソッドの戻り値を保存する。
    allImg = makeAllImage();
}

Eigen::MatrixXd FocalStack::makeAllImage() const {
    // 処理フロー 1: shape (C, 0)の空配列Jを作成する。
    Eigen::MatrixXd J(img.dimension(1), 0);

    // 処理フロー 2: 焦点スタックのK枚を格納順に処理する。
    for (Eigen::Index imageIndex = 0; imageIndex < img.dimension(0); ++imageIndex) {
        // 処理フロー 3: getFlattenedImage()メソッドを呼び出し、指定画像をshape (C, HW)へ変形する。
        const Eigen::MatrixXd flattenedImage = getFlattenedImage(imageIndex);

        // 処理フロー 4: flattenedImageをJの画素方向へ追加する。
        const Eigen::Index previousWidth = J.cols();
        J.conservativeResize(Eigen::NoChange, previousWidth + flattenedImage.cols());
        J.rightCols(flattenedImage.cols()) = flattenedImage;
    }

    // 処理フロー 5: shape (C, KHW)の連結済み行列Jを返す。
    return J;
}

Eigen::MatrixXd FocalStack::getFlattenedImage(Eigen::Index imageIndex) const {
    // C++版では入力チェックに使用する処理フロー1〜2を省略する。
    // imageIndexの有効範囲[0, K)は呼び出し側が保証する。

    // 処理フロー 3: 指定されたshape (C, H, W)の画像を取得する。
    const Eigen::Tensor<double, 3> image = img.chip(imageIndex, 0);

    // 処理フロー 4: 高さHと幅Wの軸を行優先で1つの画素軸へ変形する。
    // Tensorのメモリ配置に依存せず、p=y*W+xの位置へ格納する。
    Eigen::MatrixXd flattenedImage(image.dimension(0), image.dimension(1) * image.dimension(2));
    for (Eigen::Index c = 0; c < image.dimension(0); ++c) {
        for (Eigen::Index y = 0; y < image.dimension(1); ++y) {
            for (Eigen::Index x = 0; x < image.dimension(2); ++x) {
                flattenedImage(c, y * image.dimension(2) + x) = image(c, y, x);
            }
        }
    }

    // 処理フロー 5: shape (C, HW)のflattenedImageを返す。
    return flattenedImage;
}

std::pair<Eigen::Tensor<double, 3>, Eigen::MatrixXd> _calcDataCost(const FocalStack& focalStack) {
    // これまでのC++変換方針に合わせ、入力チェックは行わない。

    // 処理フロー 1: focalStack.imgから焦点スタック画像を取得し、K、C、H、Wを取得する。
    const Eigen::Tensor<double, 4>& images = focalStack.img;
    const Eigen::Index imageCount = images.dimension(0);
    const Eigen::Index channelCount = images.dimension(1);
    const Eigen::Index imageHeight = images.dimension(2);
    const Eigen::Index imageWidth = images.dimension(3);

    // 処理フロー 2: shape (K, H, W)のdataCostを作成する。
    Eigen::Tensor<double, 3> dataCost(imageCount, imageHeight, imageWidth);
    // テスト用に最後の画像の集約結果を保持する。
    Eigen::MatrixXd sharpness(imageHeight, imageWidth);

    // 処理フロー 3: 各画像を格納順にfor文で取り出す。
    for (Eigen::Index k = 0; k < imageCount; ++k) {
        const Eigen::Tensor<double, 3> image = images.chip(k, 0);

        // 処理フロー 4: 取り出した画像を255で割り、同じshapeのnormalizedImageを作成する。
        Eigen::Tensor<double, 3> normalizedImage(channelCount, imageHeight, imageWidth);
        normalizedImage = image / 255.0;

        // 処理フロー 5: _calcPixelGradientStrength()の5要素の戻り値から先頭のpixelGradientStrengthを取得する。
        const Eigen::MatrixXd pixelGradientStrength =
            std::get<0>(_calcPixelGradientStrength(normalizedImage));

        // 処理フロー 6: _calcGaussianWeightedSharpness()の戻り値からsharpnessを取得する。
        sharpness = std::get<0>(_calcGaussianWeightedSharpness(pixelGradientStrength));

        // 処理フロー 7: sharpnessを追加変換せず、画像kのデータコストとして格納する。
        for (Eigen::Index y = 0; y < imageHeight; ++y) {
            for (Eigen::Index x = 0; x < imageWidth; ++x) {
                dataCost(k, y, x) = sharpness(y, x);
            }
        }
        // 処理フロー 8: 次の画像について処理フロー3から7を繰り返す。
    }

    // 処理フロー 9: 全画像の処理後、dataCost、最後の画像のsharpnessの順で返す。
    return {std::move(dataCost), std::move(sharpness)};
}

std::tuple<double, double, double> 
_calcTotalCost(const Eigen::Tensor<double, 3>& dataCost, const Eigen::MatrixXi& labelMap, double smoothnessWeight) {
    // これまでのC++変換方針に合わせ、入力チェックは行わない。

    // 処理フロー 1: dataCostのshapeから画像サイズを取得する。
    const auto shape = dataCost.dimensions();  // (K, H, W)
    const Eigen::Index imageHeight = shape[1];
    const Eigen::Index imageWidth = shape[2];

    // 処理フロー 2: 画像内の右隣と下隣だけから隣接画素組リストを作成する。
    // 各組は{始点y, 始点x, 終点y, 終点x}の順で保持する。
    std::vector<std::array<Eigen::Index, 4>> neighbors;
    for (Eigen::Index y = 0; y < imageHeight; ++y) {
        for (Eigen::Index x = 0; x < imageWidth; ++x) {
            if (x + 1 < imageWidth) neighbors.push_back({y, x, y, x + 1});
            if (y + 1 < imageHeight) neighbors.push_back({y, x, y + 1, x});
        }
    }

    // 処理フロー 3: データ項dataTermと平滑化項smoothnessTermを0で初期化する。
    double dataTerm = 0.0;
    double smoothnessTerm = 0.0;

    // 処理フロー 4: 各画素座標(y, x)をfor文で取り出す。
    for (Eigen::Index y = 0; y < imageHeight; ++y) {
        for (Eigen::Index x = 0; x < imageWidth; ++x) {
            // 処理フロー 5: 指定ラベルのデータコストをdataTermへ加算する。
            dataTerm += dataCost(labelMap(y, x), y, x);
        }
    }

    // 処理フロー 6: 隣接画素組リストを走査し、ラベル差の絶対値を加算する。
    // 始点と終点はneighbersの各要素から取得する
    for (const auto& neighbor : neighbors) {
        const std::int64_t firstLabel = labelMap(neighbor[0], neighbor[1]);
        const std::int64_t secondLabel = labelMap(neighbor[2], neighbor[3]);
        smoothnessTerm += static_cast<double>(std::abs(firstLabel - secondLabel));
    }

    // 処理フロー 7: データ項と重み付き平滑化項を合計する。
    const double totalCost = dataTerm + smoothnessWeight * smoothnessTerm;

    // 処理フロー 8: totalCost、dataTerm、重みを掛ける前のsmoothnessTermの順で返す。
    return {totalCost, dataTerm, smoothnessTerm};
}

std::pair<Eigen::MatrixXi, double> 
_determineLabelsByAlphaExpansion(const Eigen::Tensor<double, 3>& dataCost, double smoothnessWeight) {
    // これまでのC++変換方針に合わせ、入力チェックは行わない。

    // 処理フロー 1: dataCostのshapeからK、H、Wを取得する。
    const Eigen::Index labelCount = dataCost.dimension(0);
    const Eigen::Index imageHeight = dataCost.dimension(1);
    const Eigen::Index imageWidth = dataCost.dimension(2);

    // 処理フロー 2: 入力条件を呼び出し側が保証したdataCostを全ラベル・全画素の参照に使用する。

    // 処理フロー 3: 全画素をラベル0で初期化し、現在のラベル番号nを0とする。
    Eigen::MatrixXi labelMap = Eigen::MatrixXi::Zero(imageHeight, imageWidth);
    Eigen::Index n = 0;

    // 処理フロー 4: 初期ラベルの総コストをcurrentCostとして取得する。
    double currentCost = std::get<0>(_calcTotalCost(dataCost, labelMap, smoothnessWeight));
    while (n + 1 < labelCount) {
        // 処理フロー 5: 候補が存在する場合、現在のラベルマップを複製する。
        Eigen::MatrixXi temporaryLabelMap = labelMap;
        for (Eigen::Index y = 0; y < imageHeight; ++y) {
            for (Eigen::Index x = 0; x < imageWidth; ++x) {
                // 処理フロー 6: 現在のラベルと候補n + 1のデータコストを取得する。
                const double currentDataCost = dataCost(labelMap(y, x), y, x);
                const double candidateDataCost = dataCost(n + 1, y, x);

                // 処理フロー 7: 候補のデータコストが小さい画素だけを仮置きする。
                if (candidateDataCost < currentDataCost) {
                    temporaryLabelMap(y, x) = static_cast<int>(n + 1);
                }
            }
        }

        // 処理フロー 8: 仮置きラベルの総コストをtemporaryCostとして取得する。
        const double temporaryCost =
            std::get<0>(_calcTotalCost(dataCost, temporaryLabelMap, smoothnessWeight));

        // 処理フロー 9: 総コストが厳密に減少する場合だけ採用する。
        if (temporaryCost < currentCost) {
            labelMap = std::move(temporaryLabelMap);
            currentCost = temporaryCost;
        }

        // 処理フロー 10: nを増やし、残りの候補について処理フロー5から9を繰り返す。
        ++n;
    }

    // 処理フロー 11: 全候補の処理後にlabelMapとcurrentCostを返す。
    return {labelMap, currentCost};
}

std::pair<Eigen::Tensor<double, 3>, Eigen::MatrixXi> _initAIFImage(const FocalStack& focalStack, double smoothnessWeight) {
    // これまでのC++変換方針に合わせ、入力チェックは行わない。

    // 処理フロー 1: focalStack.imgから焦点スタック画像を取得する。
    const auto& images = focalStack.img;
    // 処理フロー 2: 画像のshapeからK、C、H、Wを取得する。
    [[maybe_unused]] const Eigen::Index imageCount = images.dimension(0);
    const Eigen::Index channelCount = images.dimension(1);
    const Eigen::Index imageHeight = images.dimension(2);
    const Eigen::Index imageWidth = images.dimension(3);
    // 処理フロー 3: _calcDataCost()へfocalStackを渡し、dataCostを取得する。
    const auto dataCostResult = _calcDataCost(focalStack);
    const auto& dataCost = dataCostResult.first;
    // 処理フロー 4: _determineLabelsByAlphaExpansion()からlabelMapを取得する。
    const auto labelResult = _determineLabelsByAlphaExpansion(dataCost, smoothnessWeight);
    const auto& labelMap = labelResult.first;
    // 処理フロー 5: shape (C, H, W)のinitialAIFImageを作成する。
    Eigen::Tensor<double, 3> initialAIFImage(channelCount, imageHeight, imageWidth);
    // 処理フロー 6: 各画素座標(y, x)の画像インデックスを取得する。
    for (Eigen::Index y = 0; y < imageHeight; ++y) {
        for (Eigen::Index x = 0; x < imageWidth; ++x) {
            const Eigen::Index imageIndex = labelMap(y, x);
            // 処理フロー 7: 選択画像の同一座標から全チャネルを格納する。
            for (Eigen::Index c = 0; c < channelCount; ++c) {
                initialAIFImage(c, y, x) = images(imageIndex, c, y, x);
            }
        }
    }
    // 処理フロー 8: initialAIFImageとlabelMapの順で返す。
    return {std::move(initialAIFImage), labelMap};
}

std::tuple<double, Eigen::MatrixXd, Eigen::Index> _calcMSE(const Eigen::MatrixXd& blurStack, const Eigen::MatrixXd& allImg) {
    // これまでのC++変換方針に合わせ、入力チェックは行わない。

    // 処理フロー 1: blurStack.sizeから全要素数elementCountを取得する。
    const Eigen::Index elementCount = blurStack.size();
    // 処理フロー 2: errorMat = blurStack - allImgを計算する。
    const Eigen::MatrixXd errorMat = blurStack - allImg;
    // 処理フロー 3: errorMatの各要素を二乗し、squaredErrorを作成する。
    const Eigen::ArrayXXd squaredError = errorMat.array().square();
    // 処理フロー 4: squaredErrorの全要素を合計する。
    const double totalError = squaredError.sum();
    // 処理フロー 5: 合計値をelementCountで割り、MSEを求める。
    const double MSE = totalError / static_cast<double>(elementCount);
    // 処理フロー 6: MSE、errorMat、elementCountの順で返す。
    return {MSE, errorMat, elementCount};
}

Eigen::VectorXd _calcBlurPixel(const Eigen::Tensor<double, 3>& AIFImage, const Eigen::MatrixXd& blurKernel, Eigen::Index x, Eigen::Index y) {
    // これまでのC++変換方針に合わせ、入力チェックは行わない。

    // 処理フロー 1: 入力を受け取り、チャネルごとの集計配列を0で初期化する。
    Eigen::VectorXd blurPixel = Eigen::VectorXd::Zero(AIFImage.dimension(0));
    // 処理フロー 2: カーネル中心を求める。
    const Eigen::Index r = blurKernel.rows() / 2;
    // 処理フロー 3: 相対座標u・vをそれぞれ-rからrまで取り出す。
    for (Eigen::Index v = -r; v <= r; ++v) {
        for (Eigen::Index u = -r; u <= r; ++u) {
            // 処理フロー 4: 参照座標が画像の範囲内か判定する。
            const Eigen::Index sourceY = y + v;
            const Eigen::Index sourceX = x + u;
            const bool inside = sourceY >= 0 && sourceY < AIFImage.dimension(1) &&
                                sourceX >= 0 && sourceX < AIFImage.dimension(2);
            for (Eigen::Index c = 0; c < AIFImage.dimension(0); ++c) {
                // 処理フロー 5: カーネルを反転せず、画像値または範囲外の0と掛ける。
                const double pixel = inside ? AIFImage(c, sourceY, sourceX) : 0.0;
                const double product = blurKernel(v + r, u + r) * pixel;
                // 処理フロー 6: 積をチャネルごとに合計する。再正規化は行わない。
                blurPixel(c) += product;
            }
        }
    }
    // 処理フロー 7: 合計値が255を超えるチャネルだけ255にする。
    blurPixel = blurPixel.cwiseMin(255.0);
    // 処理フロー 8: 入力画像と同じdouble型の(C,)の配列を返す。
    return blurPixel;
}

double
_calcLinearBlurPixel(const Eigen::VectorXd& inputVector, const Eigen::MatrixXd& blurKernel, Eigen::Index H, Eigen::Index W, Eigen::Index x, Eigen::Index y) {
    // 仕様に従い入力チェックは行わず、型・寸法・要素数・値域は呼び出し側が保証する。
    // 処理フロー 1: blurPixelを0で初期化し、r=blurKernel.rows()/2を取得する。
    double blurPixel = 0.0;
    const Eigen::Index r = blurKernel.rows() / 2;
    // 処理フロー 2: for文で相対座標v・uを-rからrまで取り出す。
    for (Eigen::Index v = -r; v <= r; ++v) {
        for (Eigen::Index u = -r; u <= r; ++u) {
            // 処理フロー 3: 参照座標refY=y+v、refX=x+uを取得する。
            const Eigen::Index refY = y + v;
            const Eigen::Index refX = x + u;
            // 処理フロー 4: 範囲内だけベクトルを参照し、同じ相対位置のカーネルとの積を加算する。
            // 範囲外は画素値0との積として扱い、配列を参照しない。
            if (refY >= 0 && refY < H && refX >= 0 && refX < W) {
                blurPixel += blurKernel(v + r, u + r) * inputVector(refY * W + refX);
            }
        }
    }
    // 処理フロー 5: 全積和の完了後、blurPixelをそのまま返す。
    return blurPixel;
}

std::tuple<Eigen::MatrixXd, double, double, Eigen::MatrixXd> 
_makeGaussianBlurKernel(double depth, double focalLength, double focusDistance, double apertureDiameter, double pixelSize, int maxKernelSize, int minBlurRadius) {
    // これまでのC++変換方針に合わせ、入力チェックは行わない。

    // 処理フロー 1: 錯乱円の実直径bとpixel単位の半径sigmaを計算する。
    const double b = apertureDiameter * std::abs(depth - focusDistance) / depth *
                     focalLength / (focusDistance - focalLength);
    const double sigma = b / (2.0 * pixelSize);
    // 処理フロー 2: 半径rとカーネル配列を用意する。
    const Eigen::Index r = maxKernelSize / 2;
    Eigen::MatrixXd blurKernel = Eigen::MatrixXd::Zero(maxKernelSize, maxKernelSize);
    // 処理フロー 3: 半径0または閾値未満なら中心だけ1とし、カーネル、b、sigma、正規化前カーネルを返す。
    if (sigma == 0.0 || sigma < minBlurRadius) {
        blurKernel(r, r) = 1.0;
        return {blurKernel, b, sigma, blurKernel};
    }
    // 処理フロー 4: 相対座標のGaussian値を[v+r, u+r]へ格納する。
    // sigmaを二乗せず、極小・極大の半径でも中心値を保持する。
    for (Eigen::Index v = -r; v <= r; ++v) {
        for (Eigen::Index u = -r; u <= r; ++u) {
            const double scaledX = static_cast<double>(u) / sigma;
            const double scaledY = static_cast<double>(v) / sigma;
            blurKernel(v + r, u + r) = std::exp(-0.5 * (scaledX * scaledX + scaledY * scaledY));
        }
    }
    // 処理フロー 4-1: テスト用に正規化前のカーネルを保持する。
    Eigen::MatrixXd beforeBlurKernel = blurKernel;
    // 処理フロー 5: 全要素の合計で割り、総和1へ正規化する。
    blurKernel /= blurKernel.sum();
    // 処理フロー 6: 正規化したカーネル、b、sigma、正規化前カーネルの順で返す。
    return {blurKernel, b, sigma, beforeBlurKernel};
}



std::tuple<double, double, Eigen::MatrixXd, Eigen::MatrixXd, Eigen::VectorXd, Eigen::VectorXd> 
_gridSearch(const Eigen::Tensor<double, 3>& AIFImage, const FocalStack& focalStack, Eigen::Index y, Eigen::Index x, int maxKernelSize, double near, double far, int SamplingNum) {
    // これまでのC++変換方針に合わせ、入力チェックは行わない。

    // 処理フロー 1: 両端を含む昇順の深度候補を作成する。
    const Eigen::VectorXd depthSamples = Eigen::VectorXd::LinSpaced(SamplingNum, near, far);
    // 処理フロー 2: 候補ごとのMSE保存用配列を用意する。
    Eigen::VectorXd MSEResult(SamplingNum);
    const Eigen::Index imageCount = focalStack.img.dimension(0);
    const Eigen::Index channelCount = focalStack.img.dimension(1);
    // 処理フロー 3: 各候補を取り出し、画素値の内部行列を用意する。
    Eigen::MatrixXd focalPixels(imageCount, channelCount);
    Eigen::MatrixXd blurPixels(imageCount, channelCount);
    for (Eigen::Index i = 0; i < SamplingNum; ++i) {
        const double depth = depthSamples(i);
        // 処理フロー 4: 各画像の対象画素の全チャネル値を格納する。
        for (Eigen::Index k = 0; k < imageCount; ++k) {
            for (Eigen::Index c = 0; c < channelCount; ++c) {
                focalPixels(k, c) = focalStack.img(k, c, y, x);
            }
            // 処理フロー 5: 光学パラメータと候補深度から局所カーネルを取得する。
            const auto kernelResult = _makeGaussianBlurKernel(
                depth, focalStack.focalLength, focalStack.focusDistance(k),
                focalStack.apertureDiameter, focalStack.pixelSize, maxKernelSize, 2);
            const auto& blurKernel = std::get<0>(kernelResult);
            // 処理フロー 6: 対象画素の畳み込み結果を画像順に格納する。
            blurPixels.row(k) = _calcBlurPixel(AIFImage, blurKernel, x, y).transpose();
        }
        // 処理フロー 7: 全画像の画素行列を転置し、候補のMSEを保存する。
        MSEResult(i) = std::get<0>(_calcMSE(blurPixels.transpose(), focalPixels.transpose()));
    }
    // 処理フロー 8: 最小MSEの候補を取得する。同点では先頭を選ぶ。
    Eigen::Index optMSEIdx = 0;
    for (Eigen::Index i = 1; i < SamplingNum; ++i) {
        if (MSEResult(i) < MSEResult(optMSEIdx)) optMSEIdx = i;
    }
    // 処理フロー 9: 先頭・末尾・内部に応じて近側と遠側の候補を選ぶ。
    double optNear, optFar;
    if (optMSEIdx == 0) { // 先頭
        optNear = depthSamples(0);
        optFar = depthSamples(1);
    } else if (optMSEIdx == SamplingNum - 1) { //末尾
        optNear = depthSamples(SamplingNum - 2);
        optFar = depthSamples(SamplingNum - 1);
    } else {
        optNear = depthSamples(optMSEIdx - 1); //それ以外
        optFar = depthSamples(optMSEIdx + 1);
    }
    // 処理フロー 10: 近側・遠側の深度、最終候補の元画素・生成画素、MSE配列、候補深度配列の順で返す。
    return {optNear, optFar, focalPixels, blurPixels, MSEResult, depthSamples};
}

double _calcDepthMSE(double depth, const Eigen::Tensor<double, 3>& AIFImage, const FocalStack& focalStack, Eigen::Index y, Eigen::Index x) {
    // これまでのC++変換方針に合わせ、入力チェックは行わない。

    // 処理フロー 1: K・Cを取得し、元画素・生成画素の格納用配列を用意する。
    const Eigen::Index K = focalStack.img.dimension(0);
    const Eigen::Index C = focalStack.img.dimension(1);
    Eigen::MatrixXd focalPixels(K, C);
    Eigen::MatrixXd blurPixels(K, C);
    // 処理フロー 2: 各画像の対象画素の全チャネル値を格納する。
    for (Eigen::Index k = 0; k < K; ++k) {
        for (Eigen::Index c = 0; c < C; ++c) {
            focalPixels(k, c) = focalStack.img(k, c, y, x);
        }
        // 処理フロー 3: デフォルト設定を使い、同じ画像の光学値からカーネルを取得する。
        const auto kernelResult = _makeGaussianBlurKernel(
            depth, focalStack.focalLength, focalStack.focusDistance(k),
            focalStack.apertureDiameter, focalStack.pixelSize);
        const auto& blurKernel = std::get<0>(kernelResult);
        // 処理フロー 4: x・yの順に渡し、生成した全チャネル値を格納する。
        blurPixels.row(k) = _calcBlurPixel(AIFImage, blurKernel, x, y).transpose();
    }
    // 処理フロー 5: 両配列を(C,K)へ転置し、全画像・全チャネルのMSEを取得する。
    const double MSE = std::get<0>(_calcMSE(blurPixels.transpose(), focalPixels.transpose()));
    // 処理フロー 6: 取得したMSEを返す。
    return MSE;
}

std::tuple<double, double, double, double, double, double, double, double, int>
_goldenSectionSearch(double optNear, double optFar, const Eigen::Tensor<double, 3>& AIFImage, const FocalStack& focalStack, Eigen::Index y, Eigen::Index x, int maxIteretionLim, double comvergenceTolerance) {
    // これまでのC++変換方針に合わせ、入力チェックは行わない。
    // 処理フロー 1: 探索区間・画像全体・対象座標・反復条件を受け取る。
    // 処理フロー 2: 探索区間と反復回数を初期化する。
    double Z1 = optNear;
    double Z2 = optFar;
    int iterationCount = 0;
    // 処理フロー 3: 黄金比を求める。
    const double phi = (1.0 + std::sqrt(5.0)) / 2.0;
    while (true) {
        // 処理フロー 4: 現在の区間で左側の評価点Z3を求める。
        const double Z3 = (Z2 + phi * Z1) / (1.0 + phi);
        // 処理フロー 5: 右側の評価点Z4を求める。
        const double Z4 = Z1 + (Z2 - Z3);
        // 処理フロー 6: Z3における対象画素のMSEを取得する。
        const double e3 = _calcDepthMSE(Z3, AIFImage, focalStack, y, x);
        // 処理フロー 7: 同じ条件でZ4におけるMSEを取得する。
        const double e4 = _calcDepthMSE(Z4, AIFImage, focalStack, y, x);
        // 処理フロー 8: MSEを比較し、同点なら左側の区間を残す。
        // e4 < e3 なら[Z3, Z2]、e4 >= e3 なら[Z1, Z4]の区間に更新する。
        if (e4 < e3) Z1 = Z3;
        else Z2 = Z4;
        // 処理フロー 9: 反復回数を1増やす。
        ++iterationCount;
        // 処理フロー 10: 反復上限またはMSE閾値に達したら終了する。
        if (iterationCount >= maxIteretionLim || std::min(e3, e4) <= comvergenceTolerance) {
            // 処理フロー 11: 深度、phi、更新後のZ1・Z2、最終Z3・Z4、e3・e4、反復回数iterationCountの順で返す。同点はZ3を選ぶ。
            return {e4 < e3 ? Z4 : Z3, phi, Z1, Z2, Z3, Z4, e3, e4, iterationCount};
        }
    }
}

std::tuple<Eigen::MatrixXd, double, double, double, Eigen::MatrixXd>
_optimizeDepthMap(const Eigen::Tensor<double, 3>& AIFImage, const FocalStack& focalStack) {
    // 処理フロー 1: H・W・pixelCountを取得し、出力配列・返却用スカラーと探索条件を用意する。
    const Eigen::Index imageHeight = focalStack.img.dimension(2);
    const Eigen::Index imageWidth = focalStack.img.dimension(3);
    // ===== 入力チェック開始 =====
    // cv::Rangeのint端点に収まることだけを、積を計算する前に確認する。
    // その他の画像・光学値・探索条件は従来どおり呼び出し側が保証する。
    if (imageHeight <= 0 || imageWidth <= 0 || imageHeight > std::numeric_limits<int>::max() / imageWidth) {
        throw std::invalid_argument("画像の高さと幅は正で、画素数はintの最大値以下である必要があります");
    }
    // ===== 入力チェック終了 =====
    const int pixelCount = static_cast<int>(imageHeight * imageWidth);
    Eigen::MatrixXd depthMap = Eigen::MatrixXd::Zero(imageHeight, imageWidth);
    Eigen::MatrixXd iterationMat = Eigen::MatrixXd::Zero(imageHeight, imageWidth);
    double optNear = 0.0;
    double optFar = 0.0;
    double MSE = 0.0;
    const int maxKernelSize = DfDDefaults::maxKernelSize;
    const double nearDepth = DfDDefaults::nearDepth;
    const double farDepth = DfDDefaults::farDepth;
    const int depthSamplingNum = DfDDefaults::depthSamplingNum;
    const int maxIteration = DfDDefaults::goldenSectionMaxIteration;
    const double tolerance = DfDDefaults::goldenSectionTolerance;
    // 処理フロー 2: 担当範囲の画素番号pを取り出し、y・xへ変換して処理フロー3〜5を行う。
    // 入力と公開設定は処理中に変更しない。出力配列の再確保も行わない。
    cv::parallel_for_(cv::Range(0, pixelCount), [&](const cv::Range& range) {
        for (int p = range.start; p < range.end; ++p) {
            const Eigen::Index y = p / imageWidth;
            const Eigen::Index x = p % imageWidth;
            // 処理フロー 3: _gridSearch()からこの画素専用の探索区間を取得する。
            const auto gridResult = _gridSearch(AIFImage, focalStack, y, x, maxKernelSize, nearDepth, farDepth, depthSamplingNum);
            const double localOptNear = std::get<0>(gridResult);
            const double localOptFar = std::get<1>(gridResult);
            // 処理フロー 4: 同じ画素の区間と入力を_goldenSectionSearch()へ渡す。
            const auto searchResult = _goldenSectionSearch(localOptNear, localOptFar, AIFImage, focalStack, y, x, maxIteration, tolerance);
            // 処理フロー 5: 担当要素へ深度・反復回数を格納し、右下画素だけが返却用スカラーを保存する。
            depthMap(y, x) = std::get<0>(searchResult);
            iterationMat(y, x) = std::get<8>(searchResult);
            if (p == pixelCount - 1) {
                optNear = localOptNear;
                optFar = localOptFar;
                MSE = std::min(std::get<6>(searchResult), std::get<7>(searchResult));
            }
        }
    });
    // 処理フロー 6: 全範囲の完了後、depthMap・optNear・optFar・MSE・iterationMatの順で返す。
    return std::make_tuple(std::move(depthMap), optNear, optFar, MSE, std::move(iterationMat));
}

Eigen::MatrixXd _makeGaussianFullKernel(const Eigen::MatrixXd& depthMap, const FocalStack& focalStack, int maxKernelSize) {
    // これまでのC++変換方針に合わせ、入力チェックは行わない。

    // 処理フロー 1: depthMap・focalStackを受け取り、画像枚数と高さ・幅を取得する。
    const Eigen::Index K = focalStack.img.dimension(0);
    const Eigen::Index H = focalStack.img.dimension(2);
    const Eigen::Index W = focalStack.img.dimension(3);
    // 処理フロー 2: shape (K * H * W, H * W)の行列を0で初期化する。
    Eigen::MatrixXd gaussianFullKernel = Eigen::MatrixXd::Zero(K * H * W, H * W);
    // 処理フロー 3: 焦点スタック画像のインデックスkを取り出す。
    for (Eigen::Index k = 0; k < K; ++k) {
        // 処理フロー 4: 各画像の画素座標(y, x)を取り出す。
        for (Eigen::Index y = 0; y < H; ++y) {
            for (Eigen::Index x = 0; x < W; ++x) {
                // 処理フロー 5: 深度・画像kの光学条件・指定サイズを渡し、局所カーネルを取得する。
                const Eigen::MatrixXd blurKernel = std::get<0>(_makeGaussianBlurKernel(
                    depthMap(y, x), focalStack.focalLength, focalStack.focusDistance(k),
                    focalStack.apertureDiameter, focalStack.pixelSize, maxKernelSize));
                // 処理フロー 6: 画像kと対象画素から出力行列の行番号を求める。
                const Eigen::Index fullRow = k * H * W + y * W + x;
                // 処理フロー 7: 局所カーネルの中心位置を取得する。
                const Eigen::Index r = blurKernel.rows() / 2;
                // 処理フロー 8: 相対座標v・uをそれぞれ-rからrまで取り出す。
                for (Eigen::Index v = -r; v <= r; ++v) {
                    for (Eigen::Index u = -r; u <= r; ++u) {
                        // 処理フロー 9: 参照するAIF画素の座標を求め、画像内外を判定する。
                        const Eigen::Index refY = y + v;
                        const Eigen::Index refX = x + u;
                        if (refY >= 0 && refY < H && refX >= 0 && refX < W) {
                            // 処理フロー 10: 画像内の列へ、反転しないカーネルの重みを配置する。
                            const Eigen::Index col = refY * W + refX;
                            gaussianFullKernel(fullRow, col) = blurKernel(v + r, u + r);
                        }
                    }
                }
                // 処理フロー 11: 境界の再正規化はせず、次の画素・画像へ進む。
            }
        }
    }
    // 処理フロー 12: 全画像・全画素の配置後、カーネル行列を返す。
    return gaussianFullKernel;
}

std::tuple<Eigen::Tensor<double, 3>, Eigen::VectorXd, Eigen::VectorXd, Eigen::VectorXd, Eigen::VectorXd, Eigen::VectorXd> 
_calcFISTAUpdate(const Eigen::Tensor<double, 3>& y, const Eigen::MatrixXd& A, const Eigen::Tensor<double, 3>& J, double stepSize) {
    // これまでのC++変換方針に合わせ、入力チェックは行わない。
    // 処理フロー 1: チャネル数を取得し、入力とメモリを共有しない出力配列を用意する。
    const Eigen::Index C = y.dimension(0);
    Eigen::Tensor<double, 3> xNext(C, y.dimension(1), 1);
    // 処理フロー 1-2: 最後のチャネルのテスト出力を保持する
    Eigen::VectorXd yc = Eigen::VectorXd::Zero(y.dimension(1));
    Eigen::VectorXd jc = Eigen::VectorXd::Zero(J.dimension(1));
    Eigen::VectorXd gradient = Eigen::VectorXd::Zero(y.dimension(1));
    Eigen::VectorXd residual = Eigen::VectorXd::Zero(A.rows());
    Eigen::VectorXd candidate = Eigen::VectorXd::Zero(y.dimension(1));
    // 処理フロー 2: チャネルを1つずつ取り出し、残差から近接演算までを繰り返す。
    for (Eigen::Index c = 0; c < C; ++c) {
        for (Eigen::Index i = 0; i < yc.size(); ++i) yc(i) = y(c, i, 0);
        for (Eigen::Index i = 0; i < jc.size(); ++i) jc(i) = J(c, i, 0);
        // 処理フロー 3: 対象チャネルの残差を求め、有限性を確認する。
        residual = A * yc - jc;
        if (!residual.allFinite()) throw std::domain_error("residualの要素は有限値である必要があります");
        // 処理フロー 4: 転置カーネルと残差から勾配を求め、有限性を確認する。
        gradient = 2.0 * A.transpose() * residual;
        if (!gradient.allFinite()) throw std::domain_error("gradientの要素は有限値である必要があります");
        // 処理フロー 5: 勾配ステップ後の候補を求め、投影前に有限性を確認する。
        candidate = yc - stepSize * gradient;
        if (!candidate.allFinite()) throw std::domain_error("candidateの要素は有限値である必要があります");
        // 処理フロー 6: 候補を0〜255へ投影し、対象チャネルの出力位置へ格納する。
        for (Eigen::Index i = 0; i < candidate.size(); ++i)
            xNext(c, i, 0) = std::clamp(candidate(i), 0.0, 255.0);
    }
    // 処理フロー 7: 全チャネルの処理後、xNextと最後のチャネルのyc・jc・residual・gradient・candidateを返す。
    return std::make_tuple(xNext, yc, jc, residual, gradient, candidate);
}

std::tuple<double, Eigen::MatrixXd, Eigen::VectorXd, double> 
_calcLipschitz(const Eigen::MatrixXd& gaussianFullKernel, int powerIterationTimes) {
    // これまでのC++変換方針に合わせ、入力チェックは行わない。
    // 処理フロー 1: カーネル行列Aを受け取り、列数Nを取得する。
    const Eigen::MatrixXd& A = gaussianFullKernel;
    const Eigen::Index N = A.cols();
    // 処理フロー 2: gramMatrixを1回だけ計算し、有限性を確認する。
    const Eigen::MatrixXd gramMatrix = A.transpose() * A;
    if (!gramMatrix.allFinite()) throw std::domain_error("gramMatrixの要素は有限値である必要があります");
    // 処理フロー 3: 全要素1/Nの初期ベクトルvを用意する。
    Eigen::VectorXd v = Eigen::VectorXd::Ones(N) / static_cast<double>(N);
    // 最後の反復の正規化前ベクトルとノルムを保持する。
    Eigen::VectorXd w = Eigen::VectorXd::Zero(N);
    double wNorm = 0.0;
    // 処理フロー 4: powerIterationTimes回、ベクトル更新と正規化を行う。
    for (int i = 0; i < powerIterationTimes; ++i) {
        // 処理フロー 5: gramMatrix * vでwを求め、有限性を確認する。
        w = gramMatrix * v;
        if (!w.allFinite()) throw std::domain_error("wの要素は有限値である必要があります");
        // 処理フロー 6: 有限かつ非ゼロのL2ノルムを確認してからvを正規化する。
        wNorm = w.norm();
        if (!std::isfinite(wNorm)) throw std::domain_error("wNormは有限値である必要があります");
        if (wNorm == 0.0) throw std::domain_error("wNormは0より大きい必要があります");
        v = w / wNorm;
        if (!v.allFinite()) throw std::domain_error("vの要素は有限値である必要があります");
    }
    // 処理フロー 7: 反復後のvから最大固有値を近似し、有限性を確認する。
    const double maxEigenvalue = v.dot(gramMatrix * v);
    if (!std::isfinite(maxEigenvalue)) throw std::domain_error("maxEigenvalueは有限値である必要があります");
    // 処理フロー 8: 最大固有値の2倍をLとして求め、有限性を確認する。
    const double L = 2.0 * maxEigenvalue;
    if (!std::isfinite(L)) throw std::domain_error("Lは有限値である必要があります");
    // 処理フロー 9: L、gramMatrix、最後の反復のw・wNormの順で返す。
    return std::make_tuple(L, gramMatrix, w, wNorm);
}

std::tuple<Eigen::Tensor<double, 3>, int, double, Eigen::Tensor<double, 3>> 
_FISTA(const Eigen::Tensor<double, 3>& J, const Eigen::Tensor<double, 3>& I, const Eigen::MatrixXd& A, double L, int iterationTimes, double iterationMagnification) {
    // これまでのC++変換方針に合わせ、入力チェックは行わない。
    // 処理フロー 1: 入力と反復条件を受け取り、内部行列のサイズを取得する。
    const Eigen::Index C = I.dimension(0);
    const Eigen::Index pixelCount = I.dimension(1);
    // 処理フロー 2: 初期解・補助点・加速係数を用意する。
    Eigen::Tensor<double, 3> xCurrent = I;
    Eigen::Tensor<double, 3> y = xCurrent;
    double t = 1.0;
    // 処理フロー 3: ステップサイズを求め、有限性を確認する。
    const double stepSize = 1.0 / L;
    if (!std::isfinite(stepSize)) throw std::domain_error("stepSizeは有限値である必要があります");
    // 処理フロー 4: iterationTimes回、解・加速係数・補助点を更新する。
    for (int iteration = 0; iteration < iterationTimes; ++iteration) {
        // 処理フロー 5: 実calcFISTAUpdateから次の解を取得し、有限性を確認する。
        Eigen::Tensor<double, 3> xNext = std::get<0>(_calcFISTAUpdate(y, A, J, stepSize));
        for (Eigen::Index i = 0; i < xNext.size(); ++i)
            if (!std::isfinite(xNext.data()[i])) throw std::domain_error("xNextの要素は有限値である必要があります");
        // 処理フロー 6: 次の加速係数を求め、有限性を確認する。
        const double tNext = (1.0 + std::sqrt(1.0 + 4.0 * t * t)) / 2.0;
        if (!std::isfinite(tNext)) throw std::domain_error("tNextは有限値である必要があります");
        // 処理フロー 7: 前回の解を保持して、チャネルごとに次の補助点を求める。
        Eigen::Tensor<double, 3> yNext(C, pixelCount, 1);
        for (Eigen::Index c = 0; c < C; ++c) {
            for (Eigen::Index i = 0; i < pixelCount; ++i) {
                yNext(c, i, 0) = xNext(c, i, 0) + ((t - 1.0) / tNext) *
                    (xNext(c, i, 0) - xCurrent(c, i, 0));
                if (!std::isfinite(yNext(c, i, 0))) throw std::domain_error("yNextの要素は有限値である必要があります");
            }
        }
        // 処理フロー 8: 解・補助点・加速係数を次の状態へ更新する。
        xCurrent = std::move(xNext);
        y = std::move(yNext);
        t = tNext;
    }
    // 処理フロー 9: 倍率を1度だけ適用し、切り捨てで次回用回数を求める。
    const double nextCount = std::floor(static_cast<double>(iterationTimes) * iterationMagnification);
    if (!std::isfinite(nextCount) || nextCount > std::numeric_limits<int>::max())
        throw std::domain_error("反復回数と倍率の積は有限値である必要があります");
    const int nextIterationTimes = static_cast<int>(nextCount);
    // 処理フロー 10: 最後の解、次回用反復回数、最終t・yの順で返す。
    return std::make_tuple(std::move(xCurrent), nextIterationTimes, t, std::move(y));
}

std::tuple<Eigen::Tensor<double, 3>, int, Eigen::Tensor<double, 3>, Eigen::Tensor<double, 3>, Eigen::Tensor<double, 3>> 
_optimizeAIFImage(const Eigen::MatrixXd& gaussianFullKernel, const FocalStack& focalStack, const Eigen::Tensor<double, 3>& AIFImage, int iterationTimes) {
    // これまでのC++変換方針に合わせ、入力チェックは行わない。
    // 処理フロー 1: focalStack.imgからK、C、H、Wを取得する。
    const Eigen::Index K = focalStack.img.dimension(0);
    const Eigen::Index C = focalStack.img.dimension(1);
    const Eigen::Index H = focalStack.img.dimension(2);
    const Eigen::Index W = focalStack.img.dimension(3);
    // 処理フロー 2: 入力されたカーネル行列を内部行列Aとして使用する。
    const Eigen::MatrixXd& A = gaussianFullKernel;
    // 処理フロー 3: JとIをチャネル軸付き列ベクトルへ変形する。
    Eigen::Tensor<double, 3> J(C, K * H * W, 1);
    Eigen::Tensor<double, 3> I(C, H * W, 1);
    for (Eigen::Index c = 0; c < C; ++c) {
        for (Eigen::Index i = 0; i < K * H * W; ++i) J(c, i, 0) = focalStack.allImg(c, i);
        for (Eigen::Index y = 0; y < H; ++y)
            for (Eigen::Index x = 0; x < W; ++x) I(c, y * W + x, 0) = AIFImage(c, y, x);
    }
    // 処理フロー 4: calcLipschitzへAと反復回数を渡し、Lを取得する。
    const double L = std::get<0>(_calcLipschitz(A, DfDDefaults::powerIterationTimes));
    // 処理フロー 5: FISTAを1回呼び出し、全チャネルの更新結果と次回用回数を取得する。
    const auto result = _FISTA(J, I, A, L, iterationTimes,
                              DfDDefaults::fistaIterationMagnification);
    // 処理フロー 6: 更新結果を(C,H,W)へ復元し、追加の倍率適用・クリッピングなしで、画像・次回回数・J・I・更新列ベクトルを返す。
    Eigen::Tensor<double, 3> updatedAIFImage(C, H, W);
    for (Eigen::Index c = 0; c < C; ++c)
        for (Eigen::Index y = 0; y < H; ++y)
            for (Eigen::Index x = 0; x < W; ++x) updatedAIFImage(c, y, x) = std::get<0>(result)(c, y * W + x, 0);
    return std::make_tuple(std::move(updatedAIFImage), std::get<1>(result), J, I, std::get<0>(result));
}

std::tuple<Eigen::MatrixXd, Eigen::Tensor<double, 3>, Eigen::MatrixXd, Eigen::MatrixXd, double, Eigen::MatrixXd>
_alternatingMinimization(const Eigen::Tensor<double, 3>& initialAIFImage, const FocalStack& focalStack) {
    // これまでのC++変換方針に合わせ、入力チェックは行わない。
    // 処理フロー 1: 初期AIF画像を取得し、画像枚数・チャネル数・高さ・幅を取得する。
    Eigen::Tensor<double, 3> AIFImage = initialAIFImage;
    const Eigen::Index K = focalStack.img.dimension(0);
    const Eigen::Index C = focalStack.img.dimension(1);
    const Eigen::Index H = focalStack.img.dimension(2);
    const Eigen::Index W = focalStack.img.dimension(3);
    Eigen::MatrixXd depthMap = Eigen::MatrixXd::Zero(H, W);
    // 処理フロー 2: 連結済み入力行列を取得し、FISTA初回反復数を一度だけ初期化する。
    const Eigen::MatrixXd& J = focalStack.allImg;
    int iterationTimes = DfDDefaults::fistaInitialIterationTimes;
    // 最後の周回のテスト出力を保持する。
    Eigen::MatrixXd I = Eigen::MatrixXd::Zero(C, H * W);
    Eigen::MatrixXd blurStack = Eigen::MatrixXd::Zero(C, K * H * W);
    double MSE = 0.0;
    Eigen::MatrixXd GSSiterationMap = Eigen::MatrixXd::Zero(H, W);
    // 処理フロー 3: 深度更新からMSE判定までを最大epoch回繰り返す。
    for (int epoch = 0; epoch < DfDDefaults::epoch; ++epoch) {
        // 処理フロー 4: 現在のAIF画像から深度マップと黄金分割探索の反復回数行列を取得する。
        std::cout << "optimizing depth map... now epoch: " << epoch << std::endl;
        const auto optimizeDepthMapResult = _optimizeDepthMap(AIFImage, focalStack);
        depthMap = std::get<0>(optimizeDepthMapResult);
        GSSiterationMap = std::get<4>(optimizeDepthMapResult);
        // 処理フロー 5: 更新した深度からGaussianカーネル行列を生成する。
        const Eigen::MatrixXd gaussianFullKernel = _makeGaussianFullKernel(depthMap, focalStack);
        // 処理フロー 6: AIF画像を更新し、次回用反復数を次の周回へ保持する。
        std::cout << "optimizing AIF image... now epoch: " << epoch << std::endl;
        auto update = _optimizeAIFImage(gaussianFullKernel, focalStack, AIFImage, iterationTimes);
        AIFImage = std::move(std::get<0>(update));
        iterationTimes = std::get<1>(update);
        // 処理フロー 7: 更新画像を内部行列Iへ変形し、チャネルごとにボケ画像を生成する。
        for (Eigen::Index c = 0; c < C; ++c)
            for (Eigen::Index y = 0; y < H; ++y)
                for (Eigen::Index x = 0; x < W; ++x) I(c, y * W + x) = AIFImage(c, y, x);
        const Eigen::MatrixXd& A = gaussianFullKernel;
        for (Eigen::Index c = 0; c < C; ++c) blurStack.row(c) = (A * I.row(c).transpose()).transpose();
        // 処理フロー 8: 実MSEを取得し、目標値以下なら反復を終了する。
        MSE = std::get<0>(_calcMSE(blurStack, J));
        if (MSE <= DfDDefaults::goalMSE) {
            break;
        }
    }
    // 処理フロー 9: 最後の深度・AIF画像・I・blurStack・MSE・GSSiterationMapの順で返す。
    return std::make_tuple(std::move(depthMap), std::move(AIFImage), std::move(I), std::move(blurStack), MSE, std::move(GSSiterationMap));
}

std::tuple<Eigen::MatrixXd, Eigen::Tensor<double, 3>, Eigen::MatrixXd> 
depthFromDefocus(const FocalStack& focalStack) {
    // これまでのC++変換方針に合わせ、入力チェックは行わない。
    // 処理フロー 1: 焦点スタックから初期AIF画像を作成する。
    const auto initialResult = _initAIFImage(focalStack);
    const Eigen::Tensor<double, 3>& initialAIFImage = initialResult.first;
    std::cout << "initAIFImage OK" << std::endl;
    // 処理フロー 2: 初期AIF画像から深度マップとAIF画像を交互に最適化する。
    auto result = _alternatingMinimization(initialAIFImage, focalStack);
    // MSEを表示する
    std::cout << "final MSE: " << std::get<4>(result) << std::endl;
    // 処理フロー 3: 深度マップとAIF画像をこの順で返す。
    return {std::move(std::get<0>(result)), std::move(std::get<1>(result)), std::move(std::get<5>(result))};
}


namespace Input {

std::pair<Eigen::Tensor<double, 4>, std::vector<std::string>> 
loadImagesFromDirectory(const std::string& directoryPath, const std::string& extension) {
    // ===== 入力チェック開始 =====
    if (extension.empty()) throw std::invalid_argument("拡張子は空にできません");
    // ===== 入力チェック終了 =====
    // 処理フロー 1: 拡張子を小文字へ変換し、先頭のドットを補う。
    const auto lower = [](std::string text) {
        std::transform(text.begin(), text.end(), text.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        return text;
    };
    std::string suffix = lower(extension);
    if (suffix.front() != '.') suffix.insert(suffix.begin(), '.');
    // 処理フロー 2: ディレクトリ直下を走査し、拡張子が一致する通常ファイルを収集する。
    namespace fs = std::filesystem;
    std::vector<fs::path> paths;
    try {
        const fs::path directory = fs::u8path(directoryPath);
        if (!fs::is_directory(directory))
            throw std::runtime_error("画像ディレクトリを開けません: " + directoryPath);
        for (const auto& entry : fs::directory_iterator(directory)) {
            if (entry.is_regular_file() && lower(entry.path().extension().string()) == suffix)
                paths.push_back(entry.path());
        }
    } catch (const fs::filesystem_error&) {
        throw std::runtime_error("画像ディレクトリを開けません: " + directoryPath);
    }
    // 処理フロー 3: ファイル名の辞書順に並べ、対象が0枚なら例外を送出する。
    std::sort(paths.begin(), paths.end(), [](const fs::path& a, const fs::path& b) {
        return a.filename().string() < b.filename().string();
    });
    if (paths.empty()) throw std::runtime_error("指定した拡張子の画像がありません: " + extension);
    Eigen::Tensor<double, 4> images;
    for (std::size_t k = 0; k < paths.size(); ++k) {
        // 処理フロー 4: 各画像をBGRで読み込み、最初の画像に合わせて出力Tensorを用意し、後続画像のサイズを確認する。
        cv::Mat bgr;
        try { bgr = cv::imread(paths[k].string(), cv::IMREAD_COLOR); }
        catch (const cv::Exception&) { throw std::runtime_error("画像を読み込めません: " + paths[k].string()); }
        if (bgr.empty()) throw std::runtime_error("画像を読み込めません: " + paths[k].string());
        if (k == 0) images.resize(static_cast<Eigen::Index>(paths.size()), bgr.rows, bgr.cols, 3);
        else if (bgr.rows != images.dimension(1) || bgr.cols != images.dimension(2))
            throw std::runtime_error("画像サイズが一致しません: " + paths[k].string());
        // 処理フロー 5: 各画素をRGB順のdouble値として(K,H,W,3)へ格納する。
        for (int y = 0; y < bgr.rows; ++y)
            for (int x = 0; x < bgr.cols; ++x) {
                const cv::Vec3b pixel = bgr.at<cv::Vec3b>(y, x);
                for (int c = 0; c < 3; ++c) images(static_cast<Eigen::Index>(k), y, x, c) = pixel[2 - c];
            }
    }
    // 処理フロー 6: 読み込み順にファイル名を配列へ格納する。
    std::vector<std::string> filenames;
    filenames.reserve(paths.size());
    for (const auto& path : paths) filenames.push_back(path.filename().string());
    // 処理フロー 7: shuffle()で画像を(K,C,H,W)へ変換して所有Tensorに評価し、画像Tensorとファイル名配列をこの順で返す。
    Eigen::Tensor<double, 4> channelFirstImages = images.shuffle(Eigen::array<int, 4>{0, 3, 1, 2});
    return {std::move(channelFirstImages), std::move(filenames)};
}

std::pair<Eigen::Tensor<double, 4>, std::vector<std::string>> 
loadResizeImagesFromDirectory(const std::string& directoryPath, const std::string& extension) {
    // ===== 入力チェック開始 =====
    if (extension.empty()) throw std::invalid_argument("拡張子は空にできません");
    // ===== 入力チェック終了 =====
    // 処理フロー 1: 拡張子を小文字へ変換し、先頭のドットを補う。
    const auto lower = [](std::string text) {
        std::transform(text.begin(), text.end(), text.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        return text;
    };
    std::string suffix = lower(extension);
    if (suffix.front() != '.') suffix.insert(suffix.begin(), '.');
    // 処理フロー 2: ディレクトリ直下を走査し、拡張子が一致する通常ファイルを収集する。
    namespace fs = std::filesystem;
    std::vector<fs::path> paths;
    try {
        const fs::path directory = fs::u8path(directoryPath);
        if (!fs::is_directory(directory))
            throw std::runtime_error("画像ディレクトリを開けません: " + directoryPath);
        for (const auto& entry : fs::directory_iterator(directory)) {
            if (entry.is_regular_file() && lower(entry.path().extension().string()) == suffix)
                paths.push_back(entry.path());
        }
    } catch (const fs::filesystem_error&) {
        throw std::runtime_error("画像ディレクトリを開けません: " + directoryPath);
    }
    // 処理フロー 3: ファイル名の辞書順に並べ、対象が0枚なら例外を送出する。
    std::sort(paths.begin(), paths.end(), [](const fs::path& a, const fs::path& b) {
        return a.filename().string() < b.filename().string();
    });
    if (paths.empty()) throw std::runtime_error("指定した拡張子の画像がありません: " + extension);
    Eigen::Tensor<double, 4> images;
    for (std::size_t k = 0; k < paths.size(); ++k) {
        // 処理フロー 4: 各画像をBGRで読み込み、最初の画像に合わせて出力Tensorを用意し、後続画像のサイズを確認する。
        cv::Mat bgr;
        try { bgr = cv::imread(paths[k].string(), cv::IMREAD_COLOR); }
        catch (const cv::Exception&) { throw std::runtime_error("画像を読み込めません: " + paths[k].string()); }
        if (bgr.empty()) throw std::runtime_error("画像を読み込めません: " + paths[k].string());
        if (k == 0) images.resize(static_cast<Eigen::Index>(paths.size()), bgr.rows, bgr.cols, 3);
        else if (bgr.rows != images.dimension(1) || bgr.cols != images.dimension(2))
            throw std::runtime_error("画像サイズが一致しません: " + paths[k].string());
        // 処理フロー 4-2: 画像をリサイズする。
        cv::Mat resizedBGR;
        cv::resize(bgr, resizedBGR, cv::Size(640, 480), 0, 0);
        // 処理フロー 5: 各画素をRGB順のdouble値として(K,H,W,3)へ格納する。
        for (int y = 0; y < resizedBGR.rows; ++y)
            for (int x = 0; x < resizedBGR.cols; ++x) {
                const cv::Vec3b pixel = resizedBGR.at<cv::Vec3b>(y, x);
                for (int c = 0; c < 3; ++c) images(static_cast<Eigen::Index>(k), y, x, c) = pixel[2 - c];
            }
    }
    // 処理フロー 6: 読み込み順にファイル名を配列へ格納する。
    std::vector<std::string> filenames;
    filenames.reserve(paths.size());
    for (const auto& path : paths) filenames.push_back(path.filename().string());
    // 処理フロー 7: shuffle()で画像を(K,C,H,W)へ変換して所有Tensorに評価し、画像Tensorとファイル名配列をこの順で返す。
    Eigen::Tensor<double, 4> channelFirstImages = images.shuffle(Eigen::array<int, 4>{0, 3, 1, 2});
    return {std::move(channelFirstImages), std::move(filenames)};
}

std::tuple<double, Eigen::VectorXd, double, double>
loadOpticalParametersFromDirectory(const std::string& directoryPath) {
    // 処理フロー 1: directoryPathへparams.jsonを結合し、ファイル内容を読み込む。
    const auto path = std::filesystem::u8path(directoryPath) / "params.json";
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("光学パラメータファイルを読み込めません: " + path.string());
    const std::string contents((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    if (input.bad()) throw std::runtime_error("光学パラメータファイルを読み込めません: " + path.string());
    // 処理フロー 2: FileStorageでJSONを解析する。
    cv::FileStorage params;
    try { params.open(contents, cv::FileStorage::READ | cv::FileStorage::MEMORY | cv::FileStorage::FORMAT_JSON); }
    catch (const cv::Exception&) {
        throw std::runtime_error("光学パラメータのJSONが不正です: " + path.string());
    }
    // ===== 入力チェック開始 =====
    // 処理フロー 3: ルート、必須キー、単一値と配列要素の数値型を確認する。
    if (!params.isOpened() || !params.root().isMap())
        throw std::runtime_error("光学パラメータのJSONが不正です: " + path.string());
    for (const auto* key : {"focalLength", "focusDistance", "apertureDiameter", "pixelSize"}) {
        if (params[key].isNone()) throw std::runtime_error(std::string("必須パラメータがありません: ") + key);
    }
    for (const auto* key : {"focalLength", "apertureDiameter", "pixelSize"}) {
        const cv::FileNode value = params[key];
        if (!value.isInt() && !value.isReal())
            throw std::runtime_error(std::string("パラメータの型が不正です: ") + key);
    }
    const cv::FileNode distances = params["focusDistance"];
    if (!distances.isSeq()) throw std::runtime_error("パラメータの型が不正です: focusDistance");
    for (const auto& value : distances) {
        if (!value.isInt() && !value.isReal())
            throw std::runtime_error("パラメータの型が不正です: focusDistance");
    }
    // ===== 入力チェック終了 =====
    // 処理フロー 4: focusDistanceを元の順序でEigen::VectorXdへ格納する。
    Eigen::VectorXd focusDistance(static_cast<Eigen::Index>(distances.size()));
    Eigen::Index index = 0;
    for (const auto& value : distances) focusDistance(index++) = static_cast<double>(value);
    // 処理フロー 5: focalLength、focusDistance、apertureDiameter、pixelSizeの順で返す。
    return {static_cast<double>(params["focalLength"]), std::move(focusDistance),
            static_cast<double>(params["apertureDiameter"]), static_cast<double>(params["pixelSize"])};
}

std::tuple <Eigen::Tensor<double, 4>, Eigen::Index, Eigen::Index, Eigen::Index, Eigen::Index>
makeVirtualFocalStackImages (const Eigen::Tensor<double, 3>& AIFImage, const Eigen::MatrixXd& trueDepthMap, double focalLength, const Eigen::VectorXd& focusDistance, double apertureDiameter, double pixelSize, int kernelSize) {
    // 画像生成: 合焦距離の数とAIF画像の形状から焦点スタック配列を用意する。
    const Eigen::Index K = focusDistance.size();
    const Eigen::Index C = AIFImage.dimension(0);
    const Eigen::Index H = AIFImage.dimension(1);
    const Eigen::Index W = AIFImage.dimension(2);
    Eigen::Tensor<double, 4> imgs(K, C, H, W);

    // 画像生成: 出力画素の深度と各画像の合焦距離に対応するカーネルを適用する。
    for (Eigen::Index k = 0; k < K; ++k) {
        for (Eigen::Index y = 0; y < H; ++y) {
            for (Eigen::Index x = 0; x < W; ++x) {
                const Eigen::MatrixXd blurKernel = std::get<0>(DfD::_makeGaussianBlurKernel(
                    trueDepthMap(y, x), focalLength, focusDistance(k),
                    apertureDiameter, pixelSize, kernelSize));
                const Eigen::VectorXd blurPixel = DfD::_calcBlurPixel(AIFImage, blurKernel, x, y);
                for (Eigen::Index c = 0; c < C; ++c) {
                    imgs(k, c, y, x) = blurPixel(c);
                }
            }
        }
    }
    return std::make_tuple(imgs, K, C, H, W);
}

} // namespace Input

namespace Output {

void saveDepthFromDefocusImages(const Eigen::MatrixXd& depthMap, const Eigen::Tensor<double, 3>& AIFImage, const std::string& directoryPath) {
    // 処理フロー 1: DfDDefaultsからnearDepthとfarDepthを取得する。
    const double nearDepth = DfDDefaults::nearDepth;
    const double farDepth = DfDDefaults::farDepth;

    // ===== 入力チェック開始 =====
    // 処理フロー 2: 保存先文字列、入力のshape・値域・対応関係、表示範囲の条件を確認する。
    if (directoryPath.empty()) {
        throw std::invalid_argument("保存ディレクトリは空にできません");
    }
    if (depthMap.rows() < 1 || depthMap.cols() < 1) {
        throw std::invalid_argument("深度マップの高さと幅は1以上にしてください");
    }
    if (AIFImage.dimension(0) != 3) {
        throw std::invalid_argument("AIF画像のチャネル数は3にしてください");
    }
    if (AIFImage.dimension(1) != depthMap.rows() ||
        AIFImage.dimension(2) != depthMap.cols()) {
        throw std::invalid_argument("AIF画像と深度マップの高さ・幅が一致しません");
    }
    for (Eigen::Index i = 0; i < AIFImage.size(); ++i) {
        if (!std::isfinite(AIFImage.data()[i]) ||
            AIFImage.data()[i] < 0.0 || AIFImage.data()[i] > 255.0) {
            throw std::invalid_argument("AIF画像は0以上255以下の有限値にしてください");
        }
    }
    if (!depthMap.allFinite() || (depthMap.array() <= 0.0).any()) {
        throw std::invalid_argument("深度マップは正の有限値にしてください");
    }
    if (!std::isfinite(nearDepth) || !std::isfinite(farDepth) ||
        nearDepth <= 0.0 || farDepth <= nearDepth) {
        throw std::invalid_argument(
            "表示範囲は0より大きい有限値でnearDepthよりfarDepthを大きくしてください");
    }
    // ===== 入力チェック終了 =====

    // 処理フロー 3: _makeDepthColorImage(depthMap, nearDepth, farDepth)を呼び出し、深度カラー画像、色インデックス行列、TURBO適用直後のBGR画像の順で取得する。
    const auto [depthColorImage, colorIndexMatrix, turboColorMap] =
        _makeDepthColorImage(depthMap, nearDepth, farDepth);

    cv::Mat aifBGR, depthBGR;
    try {
        // 処理フロー 4: AIF画像の各画素を取り出し、内部RGB画像へuint8で格納する。
        cv::Mat aifRGB(static_cast<int>(depthMap.rows()),
                       static_cast<int>(depthMap.cols()), CV_8UC3);
        for (Eigen::Index y = 0; y < depthMap.rows(); ++y) {
            for (Eigen::Index x = 0; x < depthMap.cols(); ++x) {
                auto& pixel = aifRGB.at<cv::Vec3b>(static_cast<int>(y), static_cast<int>(x));
                for (int c = 0; c < 3; ++c) {
                    pixel[c] = static_cast<std::uint8_t>(AIFImage(c, y, x));
                }
            }
        }

        // 処理フロー 5: cv::cvtColor()でAIF画像を保存用のBGR画像へ変換する。
        cv::cvtColor(aifRGB, aifBGR, cv::COLOR_RGB2BGR);

        // 処理フロー 6: 深度カラー画像の各画素を取り出し、保存用のBGR画像へ格納する。
        depthBGR.create(aifRGB.rows, aifRGB.cols, CV_8UC3);
        for (Eigen::Index y = 0; y < depthMap.rows(); ++y) {
            for (Eigen::Index x = 0; x < depthMap.cols(); ++x) {
                auto& pixel = depthBGR.at<cv::Vec3b>(static_cast<int>(y), static_cast<int>(x));
                for (int c = 0; c < 3; ++c) {
                    pixel[c] = depthColorImage(2 - c, y, x);
                }
            }
        }
    } catch (const cv::Exception&) {
        throw std::runtime_error("保存用画像を生成できません");
    }

    namespace fs = std::filesystem;
    fs::path directory;
    std::array<fs::path, 2> paths;
    try {
        // 処理フロー 7: std::filesystem::create_directories()で保存ディレクトリを用意する。
        directory = fs::u8path(directoryPath);
        fs::create_directories(directory);

        // 処理フロー 8: 連番を1から順に取り出し、2枚の保存先がどちらも未使用になる番号を選ぶ。
        for (std::uint64_t number = 1; ; ++number) {
            std::ostringstream suffix;
            suffix << std::setw(4) << std::setfill('0') << number << ".png";
            paths = {directory / ("AIFImage_" + suffix.str()),
                     directory / ("depthColor_" + suffix.str())};
            bool occupied = false;
            for (const auto& path : paths) {
                std::error_code error;
                const auto status = fs::symlink_status(path, error);
                if (error && error != std::errc::no_such_file_or_directory) {
                    throw std::runtime_error("保存ディレクトリを使用できません: " + directoryPath);
                }
                occupied = occupied || status.type() != fs::file_type::not_found;
            }
            if (!occupied) break;
            if (number == std::numeric_limits<std::uint64_t>::max()) {
                throw std::runtime_error("保存ディレクトリを使用できません: " + directoryPath);
            }
        }
    } catch (const fs::filesystem_error&) {
        throw std::runtime_error("保存ディレクトリを使用できません: " + directoryPath);
    }

    // 処理フロー 9: cv::imwrite()でAIF画像、深度カラー画像の順に保存し、各呼び出しの戻り値を確認する。
    const std::array<const cv::Mat*, 2> images{&aifBGR, &depthBGR};
    for (std::size_t i = 0; i < paths.size(); ++i) {
        try {
            if (!cv::imwrite(paths[i].string(), *images[i])) {
                throw std::runtime_error("画像を保存できません: " + paths[i].string());
            }
        } catch (const cv::Exception&) {
            throw std::runtime_error("画像を保存できません: " + paths[i].string());
        }
    }

    // 処理フロー 10: 両画像の保存に成功したら正常終了する。
}

std::tuple<Eigen::Tensor<std::uint8_t, 3>, Eigen::MatrixXi, Eigen::Tensor<std::uint8_t, 3>> 
_makeDepthColorImage(const Eigen::MatrixXd& depthMap, double nearDepth, double farDepth) {
    // ===== 入力チェック開始 =====
    // 処理フロー 1: 深度マップのshape・値、nearDepth・farDepthの条件を確認する。
    if (depthMap.rows() < 1 || depthMap.cols() < 1) {
        throw std::invalid_argument("深度マップの高さと幅は1以上にしてください");
    }
    if (!depthMap.allFinite() || (depthMap.array() <= 0.0).any()) {
        throw std::invalid_argument("深度マップは正の有限値にしてください");
    }
    if (!std::isfinite(nearDepth) || !std::isfinite(farDepth) ||
        nearDepth <= 0.0 || farDepth <= nearDepth) {
        throw std::invalid_argument(
            "表示範囲は0より大きい有限値でnearDepthよりfarDepthを大きくしてください");
    }
    // ===== 入力チェック終了 =====

    const Eigen::Index height = depthMap.rows();
    const Eigen::Index width = depthMap.cols();
    try {
        // 処理フロー 2: H×Wの8bit単一チャネル画像と、H×Wの整数行列colorIndexMatrixを初期化する。
        cv::Mat indexImage(static_cast<int>(height), static_cast<int>(width), CV_8UC1);
        Eigen::MatrixXi colorIndexMatrix(height, width);

        // 処理フロー 3: 深度マップの各画素を取り出し、表示範囲へ制限して色インデックスを計算し、同じ値を単一チャネル画像とcolorIndexMatrixへ格納する。
        for (Eigen::Index y = 0; y < height; ++y) {
            for (Eigen::Index x = 0; x < width; ++x) {
                const double zClipped = std::clamp(depthMap(y, x), nearDepth, farDepth);
                const int index = static_cast<int>(std::lround(
                    255.0 * ((farDepth - zClipped) / (farDepth - nearDepth))));
                colorIndexMatrix(y, x) = index;
                indexImage.at<std::uint8_t>(static_cast<int>(y), static_cast<int>(x)) =
                    static_cast<std::uint8_t>(index);
            }
        }

        // 処理フロー 4: TURBOの色対応表を反転して深度の色インデックス画像へ適用し、生成したBGR画像を保持する。
        // 処理フロー 4-1: 0〜255を順に格納した256×1の単一チャネル画像を作成する。
        cv::Mat lutIndices(256, 1, CV_8UC1);
        for (int i = 0; i < 256; ++i) {
            lutIndices.at<std::uint8_t>(i, 0) = static_cast<std::uint8_t>(i);
        }

        // 処理フロー 4-2: cv::applyColorMap()でTURBOの256色のBGR色対応表を取得する。
        cv::Mat turboLUT;
        cv::applyColorMap(lutIndices, turboLUT, cv::COLORMAP_TURBO);

        // 処理フロー 4-3: cv::flip()で色対応表の行順を反転する。
        cv::Mat reversedLUT;
        cv::flip(turboLUT, reversedLUT, 0);

        // 処理フロー 4-4: cv::applyColorMap()へ深度の色インデックス画像と反転色対応表を渡し、BGR画像を取得する。
        cv::Mat bgrImage;
        cv::applyColorMap(indexImage, bgrImage, reversedLUT);

        // 処理フロー 4-5: BGR画像の各画素を(3,H,W)のuint8 Tensor turboColorMapへ格納する。
        Eigen::Tensor<std::uint8_t, 3> turboColorMap(3, height, width);
        for (Eigen::Index y = 0; y < height; ++y) {
            for (Eigen::Index x = 0; x < width; ++x) {
                const cv::Vec3b pixel = bgrImage.at<cv::Vec3b>(
                    static_cast<int>(y), static_cast<int>(x));
                for (int c = 0; c < 3; ++c) {
                    turboColorMap(c, y, x) = pixel[c];
                }
            }
        }

        // 処理フロー 5: (3,H,W)のuint8 Tensorを初期化し、カラー画像の各BGR画素をRGBのチャネル順へ対応させて格納する。
        Eigen::Tensor<std::uint8_t, 3> depthColorImage(3, height, width);
        for (Eigen::Index y = 0; y < height; ++y) {
            for (Eigen::Index x = 0; x < width; ++x) {
                for (int c = 0; c < 3; ++c) {
                    depthColorImage(c, y, x) = turboColorMap(2 - c, y, x);
                }
            }
        }

        // 処理フロー 6: 作成したRGB Tensor、colorIndexMatrix、turboColorMapの順で組み立てて返す。
        return {std::move(depthColorImage), std::move(colorIndexMatrix), std::move(turboColorMap)};
    } catch (const cv::Exception&) {
        throw std::runtime_error("保存用画像を生成できません");
    }
}

} // namespace Output

} // namespace DfD
