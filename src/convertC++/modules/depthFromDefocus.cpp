#include "depthFromDefocus.hpp"

#include <cmath>

Eigen::MatrixXd makeGaussianWeight(double mu) {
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

std::pair<Eigen::MatrixXd, Eigen::MatrixXd> calcGaussianWeightedSharpness(
    const Eigen::MatrixXd& pixelGradientStrength, double mu) {
    // 前回のC++変換方針に合わせ、入力チェックは行わない。

    // 処理フロー 1: makeGaussianWeight(mu)へmuのみを渡し、shape (patchSize, patchSize)のgaussianWeightを取得する。
    Eigen::MatrixXd gaussianWeight = makeGaussianWeight(mu);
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
