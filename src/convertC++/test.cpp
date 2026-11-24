#include <iomanip>
#include <iostream>

#include "include/depthFromDefocus.hpp"

int main() {
    // 入力準備: (C, H, W) = (2, 3, 3)のAIF画像を固定整数で作成する。
    Eigen::Tensor<double, 3> AIFImage(2, 3, 3);
    AIFImage.setValues({
        {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}},
        {{11, 12, 13}, {14, 15, 16}, {17, 18, 19}}
    });

    // 入力準備: 総和1の3×3 Gaussianカーネルを作成する。
    Eigen::MatrixXd blurKernel(3, 3);
    blurKernel << 1, 2, 1,
                  2, 4, 2,
                  1, 2, 1;
    blurKernel /= 16.0;

    // 対象の実行: 画像中央(x, y) = (1, 1)の全チャネルを計算する。
    const Eigen::Index x = 1;
    const Eigen::Index y = 1;
    const Eigen::VectorXd blurPixel = calcBlurPixel(AIFImage, blurKernel, x, y);

    // 関数の戻り値だけを表示する。
    std::cout << std::setprecision(17) << "blurPixel:\n" << blurPixel << '\n';
    return 0;
}
