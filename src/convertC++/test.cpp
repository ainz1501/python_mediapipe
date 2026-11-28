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

    // 入力準備: (KHW, HW)=(12,6)のカーネル行列を用意する。
    // 上6行が画像0、下6行が画像1。列はy*W+x順で同じ画素位置へ対応する。
    Eigen::MatrixXd gaussianFullKernel = Eigen::MatrixXd::Zero(12, 6);
    gaussianFullKernel.topRows(6).setIdentity();
    gaussianFullKernel.bottomRows(6).setIdentity();

    // 入力準備: 現在の反復回数100を維持する。
    const int iterationTimes = 100;

    return 0;
}
