#include "include/depthFromDefocus.hpp"
#include <iostream>

int main() {
    // 入力準備: 2チャネルの3×3画像をCHW形式で用意する。
    Eigen::Tensor<double, 3> image(2, 3, 3);
    image.setValues({
        {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}},        // C=0
        {{10, 11, 12}, {13, 14, 15}, {16, 17, 18}} // C=1
    });
    const Eigen::Index H = image.dimension(1);
    const Eigen::Index W = image.dimension(2);

    // 入力準備: 総和1の3×3カーネルを作成する。
    Eigen::MatrixXd blurKernel(3, 3);
    blurKernel << 1, 2, 1,
                  2, 4, 2,
                  1, 2, 1;
    blurKernel /= 16.0;

    // 実関数は1チャネルずつ受け取るため、チャネルごとに平坦化して呼び出す。
    for (Eigen::Index c = 0; c < image.dimension(0); ++c) {
        Eigen::VectorXd inputVector(H * W);
        for (Eigen::Index y = 0; y < H; ++y) {
            for (Eigen::Index x = 0; x < W; ++x) {
                inputVector(y * W + x) = image(c, y, x);
            }
        }

        // 左上(x,y)=(0,0)を計算する。画像外は0、境界で再正規化しない。
        const double blurPixel = DfD::_calcLinearBlurPixel(inputVector, blurKernel, H, W, 0, 0);
        std::cout << "C=" << c << ": " << blurPixel << '\n';
    }
    return 0;
}
