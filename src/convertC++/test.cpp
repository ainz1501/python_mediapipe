#include <iomanip>
#include <iostream>

#include "include/depthFromDefocus.hpp"

int main() {
    // 入力準備: 2画像分の光学パラメータと候補深度1mを設定する。
    const double focalLength = 0.05;       // 焦点距離 [m]
    Eigen::VectorXd focusDistance(2);      // 各画像の合焦距離 [m]
    focusDistance << 1.0, 2.0;
    const double apertureDiameter = 0.01;  // レンズ開口径 [m]
    const double pixelSize = 0.000005;     // ピクセルの実寸幅 [m/pixel]
    const double depth = 1.0;              // 深度 [m]

    // 対象の実行: 合焦距離を1つずつ渡し、各画像のカーネルを生成する。
    for (Eigen::Index k = 0; k < focusDistance.size(); ++k) {
        const auto [blurKernel, b, sigma, kernelSum] = makeGaussianBlurKernel(
            depth, focalLength, focusDistance(k), apertureDiameter, pixelSize);

        // 各画像について関数の4つの戻り値だけを表示する。
        std::cout << std::setprecision(17)
                  << "blurKernel[K=" << k << "]:\n" << blurKernel << '\n'
                  << "b[K=" << k << "]: " << b << '\n'
                  << "sigma[K=" << k << "]: " << sigma << '\n'
                  << "kernelSum[K=" << k << "]: " << kernelSum << '\n';
    }
    return 0;
}
