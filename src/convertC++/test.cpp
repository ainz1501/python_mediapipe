#include "include/depthFromDefocus.hpp"
#include <iostream>

int main() {
    // 入力準備: 行と列を区別できる2チャネル・2×3のAIF画像を作成する。
    Eigen::Tensor<double, 3> initialAIFImage(2, 2, 3);
    initialAIFImage.setValues({
        {{21, 22, 23}, {24, 25, 26}},  // C=0
        {{31, 32, 33}, {34, 35, 36}}   // C=1
    });
    // 内部行列I(C, HW)へ並べる際の初期値: C=0は21〜26、C=1は31〜36。

    // 入力準備: (K, C, H, W)=(2,2,2,3)の焦点スタックを作成する。
    // 画素は行優先の連番、チャネルが変わると+10、画像が変わると+100とする。
    Eigen::Tensor<double, 4> imgs(2, 2, 2, 3);
    imgs.setValues({
        {{{1, 2, 3}, {4, 5, 6}},          // K=0, C=0
         {{11, 12, 13}, {14, 15, 16}}},   // K=0, C=1
        {{{101, 102, 103}, {104, 105, 106}},   // K=1, C=0
         {{111, 112, 113}, {114, 115, 116}}}  // K=1, C=1
    });
    // 内部行列J(C, KHW)の並び:
    // C=0: [1,2,3,4,5,6,101,102,103,104,105,106]
    // C=1: [11,12,13,14,15,16,111,112,113,114,115,116]

    // 入力準備: 正常な光学パラメータでFocalStackを構築する。
    const double focalLength = 0.05;
    Eigen::VectorXd focusDistance(2);
    focusDistance << 1.0, 2.0;
    const double apertureDiameter = 0.01;
    const double pixelSize = 1.0;  // 形状確認用。探索範囲内でボケなしのカーネルにする。
    const FocalStack focalStack(imgs, focalLength, focusDistance,
                                apertureDiameter, pixelSize);

    // 対象関数を呼び出し、戻り値を定義順に受け取る。
    const auto [depthMap, AIFImage, I, blurStack, MSE] =
        alternatingMinimization(initialAIFImage, focalStack);

    // 各出力の形状と要素を表示する。
    std::cout << "depthMap (" << depthMap.rows() << ", "
              << depthMap.cols() << "):\n" << depthMap << "\n\n";
    std::cout << "AIFImage (" << AIFImage.dimension(0) << ", "
              << AIFImage.dimension(1) << ", " << AIFImage.dimension(2)
              << "):\n";
    for (Eigen::Index c = 0; c < AIFImage.dimension(0); ++c) {
        std::cout << "C=" << c << '\n';
        for (Eigen::Index y = 0; y < AIFImage.dimension(1); ++y) {
            for (Eigen::Index x = 0; x < AIFImage.dimension(2); ++x) {
                if (x > 0) std::cout << ' ';
                std::cout << AIFImage(c, y, x);
            }
            std::cout << '\n';
        }
    }
    std::cout << "\nI (" << I.rows() << ", " << I.cols() << "):\n"
              << I << "\n\n";
    std::cout << "blurStack (" << blurStack.rows() << ", "
              << blurStack.cols() << "):\n" << blurStack << "\n\n";
    std::cout << "MSE: " << MSE << '\n';

    return 0;
}
