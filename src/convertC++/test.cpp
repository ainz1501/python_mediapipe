#include "include/depthFromDefocus.hpp"
#include <iostream>

int main() {
    // 入力準備: 1チャネルの3×3画像をCHW形式で用意する。
    Eigen::Tensor<double, 3> image(1, 3, 3);
    image.setValues({{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}});
    const Eigen::Index H = image.dimension(1);
    const Eigen::Index W = image.dimension(2);

    // 入力準備: 総和1の3×3カーネルを作成する。
    Eigen::MatrixXd blurKernel(3, 3);
    blurKernel << 1, 2, 1,
                  2, 4, 2,
                  1, 2, 1;
    blurKernel /= 16.0;

    // 内部ベクトルへの変換: 画像を行優先のy*W+x順で平坦化する。
    Eigen::VectorXd inputVector(H * W);
    for (Eigen::Index y = 0; y < H; ++y) {
        for (Eigen::Index x = 0; x < W; ++x) {
            inputVector(y * W + x) = image(0, y, x);
        }
    }

    // 実関数で左上(x,y)=(0,0)を計算する。画像外は0、境界で再正規化しない。
    const double blurPixel = DfD::_calcLinearBlurPixel(inputVector, blurKernel, H, W, 0, 0);
    std::cout << "blurPixel: " << blurPixel << '\n';
    return 0;
}
