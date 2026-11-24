#include <iomanip>
#include <iostream>

#include "include/depthFromDefocus.hpp"

int main() {
    // 入力準備: 合焦距離2m、候補深度1m、カーネルサイズ3を設定する。
    const double focalLength = 0.05;       // 焦点距離 [m]
    const double focusDistance = 2.0;     // 合焦距離 [m]
    const double apertureDiameter = 0.01;  // レンズ開口径 [m]
    const double pixelSize = 0.000005;     // ピクセルの実寸幅 [m/pixel]
    const double depth = 1.0;              // 深度 [m]
    const int maxKernelSize = 3;           // カーネルの一辺の長さ [pixel]

    // 対象の実行: 固定した合焦距離とカーネルサイズを渡す。
    const auto [blurKernel, b, sigma, beforeBlurKernel] = makeGaussianBlurKernel(
        depth, focalLength, focusDistance, apertureDiameter, pixelSize, maxKernelSize);

    // 関数の4つの戻り値だけを表示する。
    std::cout << std::setprecision(17)
              << "blurKernel:\n" << blurKernel << '\n'
              << "b: " << b << '\n'
              << "sigma: " << sigma << '\n'
              << "beforeBlurKernel:\n" << beforeBlurKernel << '\n';
    return 0;
}
