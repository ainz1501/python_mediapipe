#include <iostream>
#include <algorithm>
#include <iomanip>
#include <cmath>
#include <type_traits>

#include "include/depthFromDefocus.hpp"

int main() {
    std::cout << std::setprecision(17);

    // [個別テスト 1] calcGaussianWeightedSharpness: mu=0.5、3×3入力の既知出力。
    // 入力準備: 0と1を含む非対称な値を使い、画像端と内部の集約を確認する。
    const double mu = 0.5;
    const double tolerance = 1e-4;
    Eigen::MatrixXd pixelGradientStrength(3, 3);
    pixelGradientStrength << 0.0,   0.125, 0.25,
                             0.375, 0.5,   0.625,
                             0.75,  0.875, 1.0;
    const Eigen::MatrixXd originalInput = pixelGradientStrength;

    // 期待値: 独立したDecimalの70桁精度計算から固定した値を使う。
    Eigen::MatrixXd expectedSharpness(3, 3);
    expectedSharpness <<
        0.04758162118035284, 0.1516267447298002, 0.2233732552701998,
        0.3483732552701998,  0.5,                0.5451197658105994,
        0.5749565234498938,  0.7418662763509991, 0.7507481575397408;
    Eigen::MatrixXd expectedGaussianWeight(3, 3);
    expectedGaussianWeight <<
        0.011343736558495073, 0.0838195058022106, 0.011343736558495073,
        0.0838195058022106,   0.6193470305571773, 0.0838195058022106,
        0.011343736558495073, 0.0838195058022106, 0.011343736558495073;

    std::cout << "[個別テスト 1] mu=0.5、3×3入力のGaussian重み付き集約\n"
              << "対象関数: calcGaussianWeightedSharpness\n"
              << "概要: 画像外を0として集約し、2つの戻り値を既知出力と比較する\n"
              << "入力 mu: " << mu << "\npixelGradientStrength:\n"
              << pixelGradientStrength << '\n'
              << "実行したコード: auto [sharpness, gaussianWeight] = "
                 "calcGaussianWeightedSharpness(pixelGradientStrength, mu);\n"
              << "期待条件: 両出力は3×3、有限かつ非負、絶対誤差1e-4以下、"
                 "重みの総和1、入力保持\n"
              << "期待出力 sharpness:\n" << expectedSharpness << '\n'
              << "期待出力 gaussianWeight:\n" << expectedGaussianWeight << '\n';

    // 対象の実行: 実関数へ直接入力し、sharpness、gaussianWeightの順で受け取る。
    auto [sharpness, gaussianWeight] =
        calcGaussianWeightedSharpness(pixelGradientStrength, mu);
    static_assert(std::is_same_v<decltype(sharpness), Eigen::MatrixXd>);
    static_assert(std::is_same_v<decltype(gaussianWeight), Eigen::MatrixXd>);
    // 既定引数を省略した呼び出しもコンパイル可能であることを確認する（実行はしない）。
    static_assert(std::is_same_v<decltype(calcGaussianWeightedSharpness(
        pixelGradientStrength)), std::pair<Eigen::MatrixXd, Eigen::MatrixXd>>);

    // 比較前にshapeを確認し、不一致の場合は行列の減算を行わない。
    const bool shapeMatches = sharpness.rows() == 3 && sharpness.cols() == 3 &&
                              gaussianWeight.rows() == 3 && gaussianWeight.cols() == 3;
    bool passed = false;
    std::cout << "実際の出力 sharpness:\n" << sharpness << '\n'
              << "実際の出力 gaussianWeight:\n" << gaussianWeight << '\n';
    if (shapeMatches) {
        // 期待結果との比較: 丸めずに要素ごとの絶対誤差を求める。
        const Eigen::MatrixXd sharpnessError = (sharpness - expectedSharpness).cwiseAbs();
        const Eigen::MatrixXd weightError = (gaussianWeight - expectedGaussianWeight).cwiseAbs();
        // 不変条件: 全要素の有限性・非負性、重みの総和、入力保持を確認する。
        passed = sharpness.allFinite() && gaussianWeight.allFinite() &&
                 (sharpness.array() >= 0.0).all() &&
                 (gaussianWeight.array() >= 0.0).all() &&
                 sharpnessError.maxCoeff() <= tolerance &&
                 weightError.maxCoeff() <= tolerance &&
                 std::abs(gaussianWeight.sum() - 1.0) <= tolerance &&
                 (pixelGradientStrength.array() == originalInput.array()).all();
        std::cout << "sharpnessの絶対誤差:\n" << sharpnessError << '\n'
                  << "gaussianWeightの絶対誤差:\n" << weightError << '\n'
                  << "最大絶対誤差: " << std::max(sharpnessError.maxCoeff(), weightError.maxCoeff())
                  << "\n許容誤差: " << tolerance
                  << "\n重みの総和: " << gaussianWeight.sum() << '\n';
    }

    std::cout << "期待出力との比較: " << (passed ? "一致" : "不一致") << '\n'
              << "結果: " << (passed ? "合格" : "不合格") << '\n'
              << "個別テスト: " << (passed ? 1 : 0) << "/1件合格\n"
              << "統合テスト: 0/0件合格\n異常系テスト: 0/0件合格\n"
              << "全体: " << (passed ? 1 : 0) << "/1件合格\n";
    return passed ? 0 : 1;
}
