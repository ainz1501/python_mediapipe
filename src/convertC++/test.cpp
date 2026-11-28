#include "include/depthFromDefocus.hpp"

int main() {
    // 入力準備: 2チャネル・2画素の補助点y(C, HW, 1)を作成する。
    Eigen::Tensor<double, 3> y(2, 2, 1);
    y.setValues({
        {{1.0}, {2.0}},
        {{3.0}, {4.0}}
    });

    // 入力準備: 2画像・2画素に対応するカーネル行列A(KHW, HW)を作成する。
    Eigen::MatrixXd A(4, 2);
    A << 1.0, 0.0,
         0.0, 1.0,
         1.0, 1.0,
         2.0, 1.0;

    // 入力準備: 2画像・2チャネルの焦点スタック内部行列J(C, KHW, 1)を作成する。
    Eigen::Tensor<double, 3> J(2, 4, 1);
    J.setValues({
        {{2.0}, {1.0}, {4.0}, {5.0}},
        {{2.0}, {5.0}, {6.0}, {9.0}}
    });

    // 入力準備: 1回の勾配更新で使用する正のステップサイズを設定する。
    const double stepSize = 0.25;

    return 0;
}
