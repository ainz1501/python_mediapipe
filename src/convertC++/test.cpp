#include <iostream>

#include "include/depthFromDefocus.hpp"

int main() {
    // mu=0.5と3×3の入力行列を用意する。
    const double mu = 0.5;
    Eigen::MatrixXd pixelGradientStrength(3, 3);
    pixelGradientStrength << 0.0,   0.125, 0.25,
                             0.375, 0.5,   0.625,
                             0.75,  0.875, 1.0;

    // 2つの戻り値を受け取り、それぞれ表示する。
    auto [sharpness, gaussianWeight] =
        calcGaussianWeightedSharpness(pixelGradientStrength, mu);
    std::cout << "sharpness:\n" << sharpness << '\n';
    std::cout << "gaussianWeight:\n" << gaussianWeight << '\n';
    return 0;
}
