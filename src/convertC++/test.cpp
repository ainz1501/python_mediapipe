#include "include/depthFromDefocus.hpp"
#include <iomanip>
#include <iostream>
#include <string>

std::tuple <Eigen::Tensor<double, 4>, Eigen::Index, Eigen::Index, Eigen::Index, Eigen::Index>
makeFocalStackImages (const Eigen::Tensor<double, 3>& AIFImage, const Eigen::MatrixXd& trueDepthMap, double focalLength, const Eigen::VectorXd& focusDistance, double apertureDiameter, double pixelSize, int kernelSize) {
    // 画像生成: 合焦距離の数とAIF画像の形状から焦点スタック配列を用意する。
    const Eigen::Index K = focusDistance.size();
    const Eigen::Index C = AIFImage.dimension(0);
    const Eigen::Index H = AIFImage.dimension(1);
    const Eigen::Index W = AIFImage.dimension(2);
    Eigen::Tensor<double, 4> imgs(K, C, H, W);

    // 画像生成: 出力画素の深度と各画像の合焦距離に対応するカーネルを適用する。
    for (Eigen::Index k = 0; k < K; ++k) {
        for (Eigen::Index y = 0; y < H; ++y) {
            for (Eigen::Index x = 0; x < W; ++x) {
                const Eigen::MatrixXd blurKernel = std::get<0>(makeGaussianBlurKernel(
                    trueDepthMap(y, x), focalLength, focusDistance(k),
                    apertureDiameter, pixelSize, kernelSize));
                const Eigen::VectorXd blurPixel = calcBlurPixel(AIFImage, blurKernel, x, y);
                for (Eigen::Index c = 0; c < C; ++c) {
                    imgs(k, c, y, x) = blurPixel(c);
                }
            }
        }
    }
    return std::make_tuple(imgs, K, C, H, W);
}

int main() {
    // 入力準備: AIF画像(C, H, W) = (2, 3, 3)を作成する。
    Eigen::Tensor<double, 3> trueAIFImage(2, 3, 3);
    trueAIFImage.setValues({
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
    Eigen::VectorXd focusDistance(5);      // 各画像の合焦距離 [m]
    focusDistance << 1.0, 1.5, 2.5, 4.0, 6.0;
    const double apertureDiameter = 0.00625;  // レンズ開口径 [m]
    const double pixelSize = 0.000012;     // ピクセルの実寸幅 [m/pixel]

    auto [imgs, K, C, H, W] = makeFocalStackImages(trueAIFImage, trueDepthMap, focalLength, 
                focusDistance, apertureDiameter, pixelSize, 3);

    // 生成した画像群と光学パラメータをまとめる。
    const FocalStack focalStack(imgs, focalLength, focusDistance,
                                apertureDiameter, pixelSize);

    depthFromDefocusDefaults::maxKernelSize = 3; // ガウシアンぼかしカーネルのサイズを合わせる
    // // 出力表示: 各画像をチャネル別に取り出し、行・列の配置を保って表示する。
    // std::cout << std::setprecision(7);
    // for (Eigen::Index k = 0; k < K; ++k) {
    //     for (Eigen::Index c = 0; c < C; ++c) {
    //         Eigen::MatrixXd channelImage(H, W);
    //         for (Eigen::Index y = 0; y < H; ++y) {
    //             for (Eigen::Index x = 0; x < W; ++x) {
    //                 channelImage(y, x) = focalStack.img(k, c, y, x);
    //             }
    //         }
    //         std::cout << "K=" << k << ", C=" << c << '\n'
    //                   << channelImage << "\n\n";
    //     }
    // }

    const auto [depthMap, AIFImage] = depthFromDefocus(focalStack);

    std::cout << "Estimated Depth Map:\n" << depthMap << "\n\n";
    // 推定AIF画像をチャネルごとの(H, W)行列として表示する。
    std::cout << std::setprecision(7) << "Estimated AIF Image:\n";
    for (Eigen::Index c = 0; c < AIFImage.dimension(0); ++c) {
        Eigen::MatrixXd channelImage(AIFImage.dimension(1), AIFImage.dimension(2));
        for (Eigen::Index y = 0; y < AIFImage.dimension(1); ++y) {
            for (Eigen::Index x = 0; x < AIFImage.dimension(2); ++x) {
                channelImage(y, x) = AIFImage(c, y, x);
            }
        }
        std::cout << "C=" << c << '\n' << channelImage << "\n\n";
    }

    return 0;
}
