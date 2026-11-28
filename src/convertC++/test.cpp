#include <iomanip>
#include <iostream>

#include "include/depthFromDefocus.hpp"

int main() {
    // 入力準備: 先ほどと同じ4×2の行列Aを使用する。
    Eigen::MatrixXd A(4, 2);
    A << 1.0, 0.0,
         0.0, 1.0,
         1.0, 1.0,
         2.0, 1.0;
    const int powerIterationTimes = 1;

    // 対象の実行: べき乗法を1回反復したリプシッツ定数を取得する。
    const auto [L, gramMatrix, w, wNorm] = calcLipschitz(A, powerIterationTimes);

    // 関数の戻り値だけを表示する。
    std::cout << std::setprecision(17) << "L: " << L << '\n'
              << "gramMatrix:\n" << gramMatrix << '\n'
              << "w:\n" << w << '\n'
              << "wNorm: " << wNorm << '\n';
    return 0;
}
