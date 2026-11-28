#include <iomanip>
#include <iostream>

#include "include/depthFromDefocus.hpp"

int main() {
    // 入力準備: 行と列を区別できる2チャネル・2×3のAIF画像を作成する。
    Eigen::Tensor<double, 3> AIFImage(2, 2, 3);
    AIFImage.setValues({
        {{21, 22, 23}, {24, 25, 26}},  // C=0
        {{31, 32, 33}, {34, 35, 36}}   // C=1
    });
    // 変形後I(C, HW, 1)の並び: C=0は21〜26、C=1は31〜36。

    // 入力準備: (K, C, H, W)=(2,2,2,3)の焦点スタックを作成する。
    // 画素は行優先の連番、チャネルが変わると+10、画像が変わると+100とする。
    Eigen::Tensor<double, 4> imgs(2, 2, 2, 3);
    imgs.setValues({
        {{{1, 2, 3}, {4, 5, 6}},          // K=0, C=0
         {{11, 12, 13}, {14, 15, 16}}},   // K=0, C=1
        {{{101, 102, 103}, {104, 105, 106}},   // K=1, C=0
         {{111, 112, 113}, {114, 115, 116}}}  // K=1, C=1
    });
    // 変形後J(C, KHW, 1)の並び:
    // C=0: [1,2,3,4,5,6,101,102,103,104,105,106]
    // C=1: [11,12,13,14,15,16,111,112,113,114,115,116]

    // 入力準備: 正常な光学パラメータでFocalStackを構築する。
    const double focalLength = 0.05;
    Eigen::VectorXd focusDistance(2);
    focusDistance << 1.0, 2.0;
    const double apertureDiameter = 0.01;
    const double pixelSize = 0.000005;
    const FocalStack focalStack(imgs, focalLength, focusDistance,
                                apertureDiameter, pixelSize);

    // 焦点スタックの画像配列から画像枚数・チャネル数・高さ・幅を取得する。
    const Eigen::Index K = focalStack.img.dimension(0);
    const Eigen::Index C = focalStack.img.dimension(1);
    const Eigen::Index H = focalStack.img.dimension(2);
    const Eigen::Index W = focalStack.img.dimension(3);

    // 入力準備: (KHW, HW)=(12,6)のカーネル行列を用意する。
    // 上6行が画像0、下6行が画像1。列はy*W+x順で同じ画素位置へ対応する。
    Eigen::MatrixXd gaussianFullKernel = Eigen::MatrixXd::Zero(12, 6);
    gaussianFullKernel.topRows(6).setIdentity();
    gaussianFullKernel.bottomRows(6).setIdentity();

    // 入力準備: 現在の反復回数100を維持する。
    const int iterationTimes = 100;

    // 対象の実行: 更新画像、次回反復数、変形後J・I、更新後列ベクトルを取得する。
    const auto [updatedAIFImage, nextIterationTimes, J, I, updatedI] = optimizeAIFImage(
        gaussianFullKernel, focalStack, AIFImage, iterationTimes);

    // 取得した寸法と各戻り値を表示する。画像は2×3、内部ベクトルは要素順に横並びとする。
    std::cout << std::setprecision(17)
              << "K: " << K << "\nC: " << C << "\nH: " << H << "\nW: " << W << '\n';
    for (Eigen::Index c = 0; c < C; ++c) {
        const Eigen::Tensor<double, 2> image = updatedAIFImage.chip(c, 0);
        std::cout << "updatedAIFImage C=" << c << ":\n" << image << '\n';
    }
    std::cout << "nextIterationTimes: " << nextIterationTimes << '\n';
    for (Eigen::Index c = 0; c < C; ++c) {
        std::cout << "J C=" << c << ":";
        for (Eigen::Index i = 0; i < K * H * W; ++i) std::cout << ' ' << J(c, i, 0);
        std::cout << '\n';
    }
    for (Eigen::Index c = 0; c < C; ++c) {
        std::cout << "I C=" << c << ":";
        for (Eigen::Index i = 0; i < H * W; ++i) std::cout << ' ' << I(c, i, 0);
        std::cout << '\n';
    }
    for (Eigen::Index c = 0; c < C; ++c) {
        std::cout << "updatedI C=" << c << ":";
        for (Eigen::Index i = 0; i < H * W; ++i) std::cout << ' ' << updatedI(c, i, 0);
        std::cout << '\n';
    }

    return 0;
}
