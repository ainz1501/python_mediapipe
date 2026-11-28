#include <iomanip>
#include <iostream>

#include "include/depthFromDefocus.hpp"

int main() {
    // 入力準備: 前々回の補助点yを初期画像I(C, HW, 1)として使用する。
    Eigen::Tensor<double, 3> I(2, 2, 1);
    I.setValues({
        {{1.0}, {2.0}},
        {{3.0}, {4.0}}
    });

    // 入力準備: 前々回と同じ焦点スタック内部行列J(C, KHW, 1)を使用する。
    Eigen::Tensor<double, 3> J(2, 4, 1);
    J.setValues({
        {{2.0}, {1.0}, {4.0}, {5.0}},
        {{2.0}, {5.0}, {6.0}, {9.0}}
    });

    // 入力準備: 前回と同じ4×2の行列Aを使用する。
    Eigen::MatrixXd A(4, 2);
    A << 1.0, 0.0,
         0.0, 1.0,
         1.0, 1.0,
         2.0, 1.0;

    // 入力準備: 現在のべき乗法100回の設定を維持し、先頭出力Lを取得する。
    const int powerIterationTimes = 100;
    const double L = std::get<0>(calcLipschitz(A, powerIterationTimes));

    // 入力準備: FISTAの今回の反復を100回、次回用反復回数の増加倍率を1.05倍にする。
    const int iterationTimes = 100;
    const double iterationMagnification = 1.05;

    // 対象の実行: 用意した入力を渡し、更新解・次回用回数・加速係数・補助点を取得する。
    const auto [updatedI, nextIterationTimes, t, y] = FISTA(
        J, I, A, L, iterationTimes, iterationMagnification);

    // ぼかし画像を作成: チャネルごとにAと更新前・更新後の画像ベクトルを掛ける。
    Eigen::MatrixXd blurStack(I.dimension(0), A.rows());
    Eigen::MatrixXd updatedBlurStack(I.dimension(0), A.rows());
    Eigen::MatrixXd allImg(J.dimension(0), J.dimension(1));
    for (Eigen::Index c = 0; c < I.dimension(0); ++c) {
        Eigen::VectorXd Ic(A.cols()), updatedIc(A.cols());
        for (Eigen::Index i = 0; i < A.cols(); ++i) {
            Ic(i) = I(c, i, 0);
            updatedIc(i) = updatedI(c, i, 0);
        }
        blurStack.row(c) = (A * Ic).transpose();
        updatedBlurStack.row(c) = (A * updatedIc).transpose();
        for (Eigen::Index i = 0; i < J.dimension(1); ++i) {
            allImg(c, i) = J(c, i, 0);
        }
    }

    // MSE比較: 更新前後のぼかし画像と同じ並びの焦点スタック行列を比較する。
    const double mseBefore = std::get<0>(calcMSE(blurStack, allImg));
    const double mseAfter = std::get<0>(calcMSE(updatedBlurStack, allImg));

    // 関数の各戻り値だけを表示する。画像と補助点はチャネル別の列ベクトルとする。
    std::cout << std::setprecision(17);
    for (Eigen::Index c = 0; c < updatedI.dimension(0); ++c) {
        const Eigen::Tensor<double, 2> channel = updatedI.chip(c, 0);
        std::cout << "updatedI C=" << c << ":\n" << channel << '\n';
    }
    std::cout << "nextIterationTimes: " << nextIterationTimes << '\n'
              << "t: " << t << '\n';
    std::cout << "stepSize: " << 1.0 / L << '\n'
              << "blurStack:\n" << blurStack << '\n'
              << "updatedBlurStack:\n" << updatedBlurStack << '\n'
              << "mseBefore: " << mseBefore << '\n'
              << "mseAfter: " << mseAfter << '\n';
    for (Eigen::Index c = 0; c < y.dimension(0); ++c) {
        const Eigen::Tensor<double, 2> channel = y.chip(c, 0);
        std::cout << "y C=" << c << ":\n" << channel << '\n';
    }

    return 0;
}
