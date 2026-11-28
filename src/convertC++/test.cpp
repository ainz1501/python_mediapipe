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

    // 対象の実行: AIF画像と焦点スタックを渡し、深度マップと最後の画素の探索区間を取得する。
    const auto [depthMap, optNear, optFar] = optimizeDepthMap(AIFImage, focalStack);

    // 関数の戻り値だけを表示する。
    std::cout << std::setprecision(17)
              << "depthMap:\n" << depthMap << '\n'
              << "optNear: " << optNear << '\n'
              << "optFar: " << optFar << '\n';

    return 0;
}
