#include <iomanip>
#include <iostream>

#include "include/depthFromDefocus.hpp"

int main() {
    // 入力準備: (C, H, W) = (2, 3, 3)のAIF画像を固定整数で作成する。
    Eigen::Tensor<double, 3> AIFImage(2, 3, 3);
    AIFImage.setValues({
        {{173, 28, 241}, {66, 195, 7}, {119, 254, 83}},
        {{42, 216, 135}, {0, 97, 188}, {231, 54, 162}}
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
