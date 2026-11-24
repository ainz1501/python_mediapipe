#include <iomanip>
#include <iostream>

#include "include/depthFromDefocus.hpp"

int main() {
    // 入力準備: 同じshape(C, N) = (2, 3)の行列を作成する。
    Eigen::MatrixXd blurStack(2, 3);
    blurStack << 1, 2, 3,
                 4, 5, 6;
    Eigen::MatrixXd allImg(2, 3);
    allImg << 0, 2, 4,
              2, 5, 8;

    // 対象の実行: 実装済みのcalcMSEへ2つの行列を直接渡す。
    const auto [MSE, errorMat, elementCount] = calcMSE(blurStack, allImg);

    // 関数の戻り値だけを表示する。
    std::cout << std::setprecision(17) << "MSE: " << MSE << '\n';
    std::cout << "errorMat:\n" << errorMat << '\n';
    std::cout << "elementCount: " << elementCount << '\n';
    return 0;
}
