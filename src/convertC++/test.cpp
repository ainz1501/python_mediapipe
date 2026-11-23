#include <iostream>

#include "include/depthFromDefocus.hpp"

int main() {
    // mu=0.5と、中心だけ1、周囲は0の計算しやすい3×3入力を用意する。
    const double mu = 0.5;
    Eigen::MatrixXd pixelGradientStrength(3, 3);
    pixelGradientStrength << 0, 0, 0,
                             0, 1, 0,
                             0, 0, 0;

    // 2つの戻り値を受け取り、それぞれ表示する。
    auto [sharpness, gaussianWeight] =
        calcGaussianWeightedSharpness(pixelGradientStrength, mu);
    std::cout << "sharpness:\n" << sharpness << '\n';
    std::cout << "gaussianWeight:\n" << gaussianWeight << '\n';
    return 0;
}
