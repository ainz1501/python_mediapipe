#include <iomanip>
#include <iostream>

#include "include/depthFromDefocus.hpp"

int main() {
    // 入力準備: AIF画像(C, H, W) = (2, 3, 3)を作成する。
    Eigen::Tensor<double, 3> AIFImage(2, 3, 3);
    AIFImage.setValues({
        {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}},
        {{11, 12, 13}, {14, 15, 16}, {17, 18, 19}}
    });

    // 入力準備: 焦点スタック画像(K, C, H, W) = (2, 2, 3, 3)を作成する。
    Eigen::Tensor<double, 4> img(2, 2, 3, 3);
    img.setValues({
        {{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}},
         {{11, 12, 13}, {14, 15, 16}, {17, 18, 19}}},
        {{{2, 3, 4}, {5, 6, 7}, {8, 9, 10}},
         {{12, 13, 14}, {15, 16, 17}, {18, 19, 20}}}
    });

    // 入力準備: これまでと同じ光学パラメータで2画像分のFocalStackを構築する。
    const double focalLength = 0.05;       // 焦点距離 [m]
    Eigen::VectorXd focusDistance(2);      // 各画像の合焦距離 [m]
    focusDistance << 1.0, 2.0;
    const double apertureDiameter = 0.01;  // レンズ開口径 [m]
    const double pixelSize = 0.000005;     // ピクセルの実寸幅 [m/pixel]
    const FocalStack focalStack(img, focalLength, focusDistance,
                                apertureDiameter, pixelSize);

    // 入力準備: 中央座標と探索条件を設定する。深度候補は1、2、3、4、5mとなる。
    const Eigen::Index y = 1;
    const Eigen::Index x = 1;
    const int maxKernelSize = 3;
    const double near = 1.0;               // 探索範囲の近側 [m]
    const double far = 5.0;                // 探索範囲の遠側 [m]
    const int SamplingNum = 5;

    // 対象の実行: 用意した入力を渡し、6つの戻り値を受け取る。
    const auto [optNear, optFar, focalPixels, blurPixels, MSEResult, depthSamples] = gridSearch(
        AIFImage, focalStack, y, x, maxKernelSize, near, far, SamplingNum);

    // 関数の各戻り値だけを表示する。
    std::cout << std::setprecision(17)
              << "optNear: " << optNear << '\n'
              << "optFar: " << optFar << '\n'
              << "focalPixels:\n" << focalPixels << '\n'
              << "blurPixels:\n" << blurPixels << '\n'
              << "MSEResult:\n" << MSEResult << '\n'
              << "depthSamples:\n" << depthSamples << '\n';

    return 0;
}
