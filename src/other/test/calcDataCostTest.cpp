#include "depthFromDefocus.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <type_traits>

namespace {
constexpr double tolerance = 1e-4;
double maximumError = 0.0;

// 表示・比較用の共通処理。実関数へ直接入力し、入出力の差し替えは行わない。
bool runCase(const char* category, int number, const char* name,
             const DfD::FocalStack& stack, const Eigen::Tensor<double, 3>& expected) {
    std::cout << '\n' << '[' << category << ' ' << number << "] " << name
              << "\n対象関数: DfD::_calcDataCost\n"
              << "概要: 正規化からGaussian集約まで実関数を接続し、既知コストと比較\n"
              << "入力 img (K,C,H,W): (" << stack.img.dimension(0) << ','
              << stack.img.dimension(1) << ',' << stack.img.dimension(2) << ','
              << stack.img.dimension(3) << ")\n";
    for (Eigen::Index k = 0; k < stack.img.dimension(0); ++k) {
        Eigen::Tensor<double, 3> image = stack.img.chip(k, 0);
        for (Eigen::Index c = 0; c < stack.img.dimension(1); ++c) {
            Eigen::Tensor<double, 2> matrix = image.chip(c, 0);
            std::cout << "K=" << k << ",C=" << c << '\n' << matrix << '\n';
        }
    }
    std::cout << "入力 focalLength [m]: " << stack.focalLength
              << "\n入力 focusDistance [m]:\n" << stack.focusDistance
              << "\n入力 apertureDiameter [m]: " << stack.apertureDiameter
              << "\n入力 pixelSize [m/pixel]: " << stack.pixelSize
              << "\n入力 imageHeight: " << stack.imageHeight << ", imageWidth: " << stack.imageWidth
              << "\n入力 allImg:\n" << stack.allImg << '\n'
              << "実行したコード: auto [dataCost, sharpness] = DfD::_calcDataCost(stack);\n"
              << "期待条件: 型Tensor<double,3>、shape(K,H,W)、全要素が有限・非負、"
                 "sharpnessは最後の画像の(H,W)行列、絶対誤差1e-4以下、全メンバー保持\n";
    const DfD::FocalStack original = stack;
    auto [dataCost, sharpness] = DfD::_calcDataCost(stack);
    static_assert(std::is_same_v<decltype(dataCost), Eigen::Tensor<double, 3>>);
    static_assert(std::is_same_v<decltype(sharpness), Eigen::MatrixXd>);

    // 期待結果との比較: shapeを先に確認し、要素を丸めずに絶対誤差を求める。
    bool passed = dataCost.dimensions() == expected.dimensions();
    std::cout << "期待shape: (" << expected.dimension(0) << ',' << expected.dimension(1)
              << ',' << expected.dimension(2) << ")\n実際のshape: (" << dataCost.dimension(0)
              << ',' << dataCost.dimension(1) << ',' << dataCost.dimension(2) << ")\n";
    for (Eigen::Index k = 0; k < expected.dimension(0); ++k) {
        Eigen::Tensor<double, 2> expectedMatrix = expected.chip(k, 0);
        std::cout << "期待出力 K=" << k << '\n' << expectedMatrix << '\n';
    }
    for (Eigen::Index k = 0; k < dataCost.dimension(0); ++k) {
        Eigen::Tensor<double, 2> actualMatrix = dataCost.chip(k, 0);
        std::cout << "実際の出力 K=" << k << '\n' << actualMatrix << '\n';
    }
    if (passed) {
        for (Eigen::Index k = 0; k < dataCost.dimension(0); ++k) {
            Eigen::MatrixXd error(dataCost.dimension(1), dataCost.dimension(2));
            for (Eigen::Index y = 0; y < dataCost.dimension(1); ++y) {
                for (Eigen::Index x = 0; x < dataCost.dimension(2); ++x) {
                    const double value = dataCost(k, y, x);
                    error(y, x) = std::abs(value - expected(k, y, x));
                    if (!std::isfinite(value) || value < 0.0 || error(y, x) > tolerance) passed = false;
                }
            }
            maximumError = std::max(maximumError, error.maxCoeff());
            std::cout << "絶対誤差 K=" << k << '\n' << error
                      << "\n最大絶対誤差: " << error.maxCoeff() << "\n許容誤差: " << tolerance << '\n';
        }
    }

    // テスト用の追加出力が最後の画像の集約結果であることを確認する。
    Eigen::Tensor<double, 2> expectedSharpness = expected.chip(expected.dimension(0) - 1, 0);
    std::cout << "期待出力 sharpness（最後の画像）:\n" << expectedSharpness
              << "\n実際の出力 sharpness:\n" << sharpness << '\n';
    bool sharpnessMatches = sharpness.rows() == expected.dimension(1) &&
                            sharpness.cols() == expected.dimension(2) &&
                            dataCost.dimensions() == expected.dimensions() &&
                            sharpness.allFinite() && (sharpness.array() >= 0.0).all();
    if (sharpnessMatches) {
        Eigen::MatrixXd error(sharpness.rows(), sharpness.cols());
        for (Eigen::Index y = 0; y < sharpness.rows(); ++y) {
            for (Eigen::Index x = 0; x < sharpness.cols(); ++x) {
                error(y, x) = std::abs(sharpness(y, x) - expectedSharpness(y, x));
                if (error(y, x) > tolerance ||
                    sharpness(y, x) != dataCost(dataCost.dimension(0) - 1, y, x)) sharpnessMatches = false;
            }
        }
        maximumError = std::max(maximumError, error.maxCoeff());
        std::cout << "sharpnessの絶対誤差:\n" << error
                  << "\n最大絶対誤差: " << error.maxCoeff() << "\n許容誤差: " << tolerance << '\n';
    }
    passed = passed && sharpnessMatches;
    std::cout << "最後の画像の期待値・dataCost末尾との比較: "
              << (sharpnessMatches ? "一致、合格" : "不一致、不合格") << '\n';

    // 不変条件: imgだけでなく、全ての光学パラメータ・派生プロパティも保持する。
    bool unchanged = stack.img.dimensions() == original.img.dimensions() &&
        stack.allImg.rows() == original.allImg.rows() && stack.allImg.cols() == original.allImg.cols() &&
        stack.focusDistance.size() == original.focusDistance.size() &&
        (stack.allImg.array() == original.allImg.array()).all() &&
        (stack.focusDistance.array() == original.focusDistance.array()).all() &&
        stack.focalLength == original.focalLength && stack.apertureDiameter == original.apertureDiameter &&
        stack.pixelSize == original.pixelSize && stack.imageHeight == original.imageHeight &&
        stack.imageWidth == original.imageWidth;
    if (stack.img.dimensions() == original.img.dimensions()) {
        for (Eigen::Index i = 0; i < stack.img.size(); ++i) {
            if (stack.img.data()[i] != original.img.data()[i]) unchanged = false;
        }
    }
    passed = passed && unchanged;
    std::cout << "全メンバー保持: " << (unchanged ? "合格" : "不合格") << '\n'
              << "期待出力との比較: " << (passed ? "一致" : "不一致") << '\n'
              << '[' << category << ' ' << number << "] " << (passed ? "合格" : "不合格") << '\n';
    return passed;
}
}  // namespace

int main() {
    std::cout << std::setprecision(17);
    int individualPassed = 0, integrationPassed = 0;
    auto finish = [&]() {
        std::cout << "\n個別テスト: " << individualPassed << "/3件合格\n"
                  << "統合テスト: " << integrationPassed << "/1件合格\n"
                  << "異常系テスト: 0/0件合格（入力チェック省略の指定）\n"
                  << "全体: " << individualPassed + integrationPassed << "/4件合格\n"
                  << "全比較の最大絶対誤差: " << maximumError << '\n';
        if (individualPassed + integrationPassed < 4) std::cout << "不合格で停止。後続ケースは未実行。\n";
        return individualPassed == 3 && integrationPassed == 1 ? 0 : 1;
    };

    // [個別テスト 1] DfD::_calcDataCost: ゼロの1画素画像はGaussian中心重みを返す。
    Eigen::Tensor<double, 4> zeroImage(1, 1, 1, 1); zeroImage.setZero();
    Eigen::VectorXd singleFocus(1); singleFocus << 1.0;
    DfD::FocalStack zeroStack(zeroImage, 0.05, singleFocus, 0.01, 0.000005);
    Eigen::Tensor<double, 3> zeroExpected(1, 1, 1);
    zeroExpected.setValues({{{0.0010249605261629328}}});
    if (!runCase("個別テスト", 1, "ゼロの1画素画像", zeroStack, zeroExpected)) return finish();
    ++individualPassed;

    // [個別テスト 2] DfD::_calcDataCost: 0と255を含む1枚の画像で正規化と最終値を確認する。
    // 期待値は既存Pythonテストの独立した高精度計算による固定値を使用する。
    Eigen::Tensor<double, 4> singleImage(1, 1, 2, 2);
    singleImage.setValues({{{{0,255},{51,204}}}});
    DfD::FocalStack singleStack(singleImage, 0.05, singleFocus, 0.01, 0.000005);
    Eigen::Tensor<double, 3> singleExpected(1, 2, 2);
    singleExpected.setValues({{{0.0004113642012207173,0.00041192175007212744},
                               {0.00041130622709030984,0.0004118633505850186}}});
    if (!runCase("個別テスト", 2, "1枚の既知画像", singleStack, singleExpected)) return finish();
    ++individualPassed;

    // [個別テスト 3] DfD::_calcDataCost: 別翻訳単位で参照する既定muにも実行中の変更が伝わる。
    // mu=0.5、半径1のGaussian中心重みは独立Decimal計算の固定値を使用する。
    const double savedMu = DfD::DfDDefaults::mu;
    DfD::DfDDefaults::mu = 0.5;
    Eigen::Tensor<double, 3> changedExpected(1, 1, 1);
    changedExpected.setConstant(0.6193470305571773);
    std::cout << "設定変更: DfD::DfDDefaults::mu = 0.5;\n";
    const bool runtimePassed = runCase("個別テスト", 3, "実行中に変更したmuを別ファイルで使用", zeroStack, changedExpected);
    DfD::DfDDefaults::mu = savedMu;
    if (!runtimePassed) return finish();
    ++individualPassed;

    // [統合テスト 1] DfD::_calcDataCost: 2枚・2チャネル・長方形画像で全実装の接続と画像順を確認する。
    Eigen::Tensor<double, 4> images(2, 2, 2, 3);
    images.setValues({{{{0,51,255},{102,153,204}},{{255,204,153},{102,51,0}}},
                      {{{10,20,30},{40,50,60}},{{70,80,90},{100,110,120}}}});
    Eigen::VectorXd focusDistance(2); focusDistance << 1.0, 2.0;
    DfD::FocalStack stack(images, 0.05, focusDistance, 0.01, 0.000005);
    Eigen::Tensor<double, 3> expected(2, 2, 3);
    expected.setValues({
        {{0.00022788471851641488,0.00022841115584947426,0.00022759453726402693},
         {0.0002277016237297681,0.00022822778909112768,0.00022741197644817333}},
        {{0.001163884085741756,0.0011670168404891697,0.0011632805100575596},
         {0.001164466830940537,0.0011676013694463243,0.001163863377169185}}
    });
    if (runCase("統合テスト", 1, "複数画像・複数チャネル・長方形", stack, expected)) ++integrationPassed;
    return finish();
}
