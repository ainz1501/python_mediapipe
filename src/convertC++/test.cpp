#include <iostream>

#include "include/depthFromDefocus.hpp"

int main() {
    // (C, H, W) = (2, 3, 3)の小規模画像を用意する。
    // 画素値は0と1なので、そのまま正規化済み画像として入力できる。
    Eigen::Tensor<double, 3> normalizedImage(2, 3, 3);
    normalizedImage.setValues({
        {{0, 0, 0}, {0, 1, 0}, {0, 0, 0}},
        {{0, 1, 0}, {0, 0, 0}, {0, 0, 0}}
    });

    // 表示専用: 3次元Tensorをチャネルごとの行列として表示する。
    const auto printTensor = [](const char* name, const Eigen::Tensor<double, 3>& tensor) {
        std::cout << name << " (C, H, W) = (" << tensor.dimension(0)
                  << ", " << tensor.dimension(1) << ", " << tensor.dimension(2) << ")\n";
        for (Eigen::Index c = 0; c < tensor.dimension(0); ++c) {
            Eigen::Tensor<double, 2> matrix = tensor.chip(c, 0);
            std::cout << "C=" << c << '\n' << matrix << "\n\n";
        }
    };
    printTensor("入力 normalizedImage", normalizedImage);

    // 実関数を呼び、仕様の順序で5つの戻り値を受け取る。
    auto [pixelGradientStrength, S, channelGradientStrength, gradientX, gradientY] =
        calcPixelGradientStrength(normalizedImage);

    // 2次元の出力はそのまま、3次元の出力はチャネルごとの行列として表示する。
    std::cout << "pixelGradientStrength（exp(-S)）:\n"
              << pixelGradientStrength << "\n\n";
    std::cout << "S（チャネル統合後の勾配強度）:\n" << S << "\n\n";
    printTensor("channelGradientStrength", channelGradientStrength);
    printTensor("gradientX", gradientX);
    printTensor("gradientY", gradientY);
    return 0;
}
