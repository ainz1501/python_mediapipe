#include "include/depthFromDefocus.hpp"
#include <iomanip>
#include <iostream>
#include <string>

int main() {
    // 入力準備: AIF画像(C, H, W) = (2, 3, 3)を作成する。
    Eigen::Tensor<double, 3> AIFImage(2, 3, 3);
    AIFImage.setValues({
        {{0, 0, 0}, {10, 10, 10}, {0, 0, 0}},
        {{10, 10, 10}, {0, 0, 0}, {10, 10, 10}}
    });

    // 入力準備: 真値となる深度マップ(H, W) = (3, 3)を作成する。
    Eigen::MatrixXd trueDepthMap(3, 3);
    trueDepthMap << 5.0, 5.0, 5.0,
                    2.5, 2.5, 2.5,
                    5.0, 5.0, 5.0;

    // 入力準備: これまでと同じ光学パラメータで2画像分のFocalStackを構築する。
    const double focalLength = 0.05;       // 焦点距離 [m]
    Eigen::VectorXd focusDistance(2);      // 各画像の合焦距離 [m]
    focusDistance << 1.0, 5.0;
    const double apertureDiameter = 0.01;  // レンズ開口径 [m]
    const double pixelSize = 0.000005;     // ピクセルの実寸幅 [m/pixel]

    // 画像生成: 合焦距離の数とAIF画像の形状から焦点スタック配列を用意する。
    const Eigen::Index K = focusDistance.size();
    const Eigen::Index C = AIFImage.dimension(0);
    const Eigen::Index H = AIFImage.dimension(1);
    const Eigen::Index W = AIFImage.dimension(2);
    const int maxKernelSize = 3;
    Eigen::Tensor<double, 4> imgs(K, C, H, W);

    // 画像生成: 出力画素の深度と各画像の合焦距離に対応するカーネルを適用する。
    for (Eigen::Index k = 0; k < K; ++k) {
        for (Eigen::Index y = 0; y < H; ++y) {
            for (Eigen::Index x = 0; x < W; ++x) {
                const Eigen::MatrixXd blurKernel = std::get<0>(makeGaussianBlurKernel(
                    trueDepthMap(y, x), focalLength, focusDistance(k),
                    apertureDiameter, pixelSize, maxKernelSize));
                const Eigen::VectorXd blurPixel = calcBlurPixel(AIFImage, blurKernel, x, y);
                for (Eigen::Index c = 0; c < C; ++c) {
                    imgs(k, c, y, x) = blurPixel(c);
                }
            }
        }
    }

    // 生成した画像群と光学パラメータをまとめる。
    const FocalStack focalStack(imgs, focalLength, focusDistance,
                                apertureDiameter, pixelSize);
    // 出力表示: 各画像をチャネル別に取り出し、行・列の配置を保って表示する。
    std::cout << std::setprecision(7);
    for (Eigen::Index k = 0; k < K; ++k) {
        for (Eigen::Index c = 0; c < C; ++c) {
            Eigen::MatrixXd channelImage(H, W);
            for (Eigen::Index y = 0; y < H; ++y) {
                for (Eigen::Index x = 0; x < W; ++x) {
                    channelImage(y, x) = focalStack.img(k, c, y, x);
                }
            }
            std::cout << "K=" << k << ", C=" << c << '\n'
                      << channelImage << "\n\n";
        }
    }

    return 0;
}
