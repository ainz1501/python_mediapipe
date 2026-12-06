#include "include/depthFromDefocus.hpp"
#include <iomanip>
#include <iostream>
#include <string>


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

    auto [imgs, K, C, H, W] = DfD::Input::makeVirtualFocalStackImages(trueAIFImage, trueDepthMap, focalLength, 
                focusDistance, apertureDiameter, pixelSize, DfD::DfDDefaults::maxKernelSize);

    // 生成した画像群と光学パラメータをまとめる。
    const DfD::FocalStack focalStack(imgs, focalLength, focusDistance,
                                apertureDiameter, pixelSize);

    DfD::DfDDefaults::goalMSE = 1e-7; // MSEの目標値を立てる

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

    const auto [depthMap, AIFImage] = DfD::depthFromDefocus(focalStack);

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
