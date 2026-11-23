#include <cmath>
#include <iomanip>
#include <iostream>

#include "include/depthFromDefocus.hpp"

int main() {
    // [個別テスト 1] calcMSE: 2チャネル・3要素の既知行列を比較する。
    // 入力準備: 同じshape(C, N) = (2, 3)の行列を作成する。
    Eigen::MatrixXd blurStack(2, 3);
    blurStack << 1, 2, 3,
                 4, 5, 6;
    Eigen::MatrixXd allImg(2, 3);
    allImg << 0, 2, 4,
              2, 5, 8;

    // 対象の実行: 実装済みのcalcMSEへ2つの行列を直接渡す。
    const double MSE = calcMSE(blurStack, allImg);

    // 期待値比較: 二乗誤差の合計10を全6要素で割った値と比較する。
    const double expectedMSE = 10.0 / 6.0;
    const bool passed = std::isfinite(MSE) && std::abs(MSE - expectedMSE) <= 1e-4;
    std::cout << std::setprecision(17)
              << "[個別テスト 1] 複数チャネル・長方形のMSE\n"
              << "対象関数: calcMSE\n"
              << "概要: 2×3行列の全6要素の平均二乗誤差を確認する\n"
              << "入力 blurStack (C,N)=(2,3):\n" << blurStack << '\n'
              << "入力 allImg (C,N)=(2,3):\n" << allImg << '\n'
              << "実行したコード: calcMSE(blurStack, allImg);\n"
              << "期待条件: 二乗誤差の総和10 / 全要素数6、相対誤差0・絶対誤差1e-4以内\n"
              << "期待出力 MSE: " << expectedMSE << '\n'
              << "実際の出力 MSE: " << MSE << '\n'
              << "期待出力との比較: " << (passed ? "一致" : "不一致") << '\n'
              << "[個別テスト 1] " << (passed ? "合格" : "不合格") << '\n'
              << "個別テスト: " << (passed ? 1 : 0) << "/1件合格\n"
              << "統合テスト: 0/0件\n異常系テスト: 0/0件\n"
              << "全体: " << (passed ? 1 : 0) << "/1件合格\n";
    return passed ? 0 : 1;
}
