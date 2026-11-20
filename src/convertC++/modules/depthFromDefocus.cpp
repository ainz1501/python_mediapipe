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
