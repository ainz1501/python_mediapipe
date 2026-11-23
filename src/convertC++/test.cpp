#include <iostream>

#include "include/depthFromDefocus.hpp"

int main() {
    // このテストで使用するデフォルト値を設定する。
    depthFromDefocusDefaults::mu = 1.0;
    depthFromDefocusDefaults::smoothnessWeight = 0.5;

    // 入力画像を(K, C, H, W) = (2, 2, 3, 3)で準備する。
    Eigen::Tensor<double, 4> img(2, 2, 3, 3);
    img.setValues({
        {{{173, 28, 241}, {66, 195, 7}, {119, 254, 83}},
         {{42, 216, 135}, {0, 97, 188}, {231, 54, 162}}},
        {{{205, 91, 14}, {148, 37, 226}, {63, 180, 109}},
         {{252, 76, 153}, {24, 201, 58}, {132, 255, 5}}}
    });

    // 光学パラメータを設定する。高さ・幅は画像からそれぞれ3として取得される。
    const double focalLength = 0.05;
    Eigen::VectorXd focusDistance(2);
    focusDistance << 1, 2;
    const double apertureDiameter = 0.01;
    const double pixelSize = 5e-06;
    const FocalStack focalStack(img, focalLength, focusDistance,
                                apertureDiameter, pixelSize);

    // 上で設定したデフォルト値を使い、初期AIF画像とラベルマップを受け取る。
    auto [initialAIFImage, labelMap] = initAIFImage(focalStack);

    // 初期AIF画像(C, H, W)をチャネルごとに3×3の行列として表示する。
    for (Eigen::Index c = 0; c < initialAIFImage.dimension(0); ++c) {
        const Eigen::Tensor<double, 2> channel = initialAIFImage.chip(c, 0);
        std::cout << "initialAIFImage C=" << c << ":\n" << channel << '\n';
    }
    // 各画素に採用された画像インデックスを表示する。
    std::cout << "labelMap:\n" << labelMap << '\n';

    return 0;
}
