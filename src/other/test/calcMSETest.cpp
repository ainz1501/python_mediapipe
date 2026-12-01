#include "depthFromDefocus.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <type_traits>

namespace {
// 実関数へ直接入力し、固定期待値・対称性・入力保持を比較する共通処理。
bool runCase(const char* category, int number, const char* name,
             const Eigen::MatrixXd& blurStack, const Eigen::MatrixXd& allImg, double expected,
             const Eigen::MatrixXd& expectedError, Eigen::Index expectedCount) {
    std::cout << '\n' << '[' << category << ' ' << number << "] " << name
              << "\n対象関数: DfD::_calcMSE\n概要: 全要素の平均二乗誤差を既知値と比較\n"
              << "入力 blurStack (" << blurStack.rows() << ',' << blurStack.cols() << "):\n" << blurStack
              << "\n入力 allImg (" << allImg.rows() << ',' << allImg.cols() << "):\n" << allImg
              << "\n実行したコード: DfD::_calcMSE(blurStack, allImg); DfD::_calcMSE(allImg, blurStack);\n"
              << "期待条件: double、有限・[0,65025]、絶対誤差1e-4以内（相対誤差0）、対称性・入力保持、errorMatはMatrixXd・同じshape・固定期待値との一致\n"
              << "期待出力 MSE: " << expected << "、入替時MSE: " << expected << '\n';

    // 実関数を両方向で呼ぶ。補助関数・入力・戻り値は差し替えない。
    const Eigen::MatrixXd originalBlur = blurStack, originalAll = allImg;
    const auto [actual, errorMat, elementCount] = DfD::_calcMSE(blurStack, allImg);
    const auto [reversed, reversedError, reversedCount] = DfD::_calcMSE(allImg, blurStack);
    static_assert(std::is_same_v<std::remove_cv_t<decltype(actual)>, double>);

    static_assert(std::is_same_v<std::remove_cv_t<decltype(errorMat)>, Eigen::MatrixXd>);
    static_assert(std::is_same_v<std::remove_cv_t<decltype(elementCount)>, Eigen::Index>);
    // 要素数は固定期待値・行数×列数と完全一致することを確認する。
    const bool countMatches = elementCount == expectedCount && reversedCount == expectedCount &&
        elementCount == blurStack.rows() * blurStack.cols();
    std::cout << "期待出力 elementCount: " << expectedCount << "、入替時: " << expectedCount
              << "\n実際の出力 elementCount: " << elementCount << "、入替時: " << reversedCount << '\n';
    // 追加出力の型・shape・符号を固定期待行列と比較する。
    bool errorMatches = errorMat.rows() == blurStack.rows() && errorMat.cols() == blurStack.cols() &&
        errorMat.rows() == expectedError.rows() && errorMat.cols() == expectedError.cols() &&
        reversedError.rows() == expectedError.rows() && reversedError.cols() == expectedError.cols();
    if (errorMatches) {
        errorMatches = errorMat.allFinite() && reversedError.allFinite() &&
            ((errorMat - expectedError).array().abs() <= 1e-4).all() &&
            ((reversedError + expectedError).array().abs() <= 1e-4).all();
    }
    std::cout << "期待出力 errorMat:\n" << expectedError
              << "\n実際の出力 errorMat:\n" << errorMat
              << "\n期待出力 入替時errorMat:\n" << -expectedError
              << "\n実際の出力 入替時errorMat:\n" << reversedError << '\n';

    // 固定期待値と比較し、計算可能な不変条件を確認する。
    const bool unchanged = blurStack.rows() == originalBlur.rows() && blurStack.cols() == originalBlur.cols() &&
        allImg.rows() == originalAll.rows() && allImg.cols() == originalAll.cols() &&
        (blurStack.array() == originalBlur.array()).all() && (allImg.array() == originalAll.array()).all();
    const bool passed = std::isfinite(actual) && std::isfinite(reversed) &&
        actual >= 0 && actual <= 65025 && reversed >= 0 && reversed <= 65025 &&
        std::abs(actual - expected) <= 1e-4 && std::abs(reversed - expected) <= 1e-4 &&
        std::abs(actual - reversed) <= 1e-4 && unchanged && errorMatches && countMatches;
    std::cout << "実際の出力 MSE: " << actual << "、入替時MSE: " << reversed
              << "\n絶対誤差: " << std::abs(actual - expected)
              << "\n入力保持: " << (unchanged ? "合格" : "不合格")
              << "\n期待出力との比較: " << (passed ? "一致" : "不一致")
              << "\n[" << category << ' ' << number << "] " << (passed ? "合格" : "不合格") << '\n';
    return passed;
}
}  // namespace

int main() {
    std::cout << std::setprecision(17);
    int individual = 0, integration = 0;
    auto finish = [&]() {
        std::cout << "\n個別テスト: " << individual << "/8件合格\n統合テスト: " << integration
                  << "/1件合格\n異常系テスト: 0/0件（入力チェック省略）\n全体: "
                  << individual + integration << "/9件合格\n";
        if (individual + integration < 9) std::cout << "最初の不合格で停止。後続ケースは未実行。\n";
        return individual == 8 && integration == 1 ? 0 : 1;
    };
    Eigen::MatrixXd a(2,2); a << 1,2,3,4;
    const Eigen::MatrixXd zero22 = Eigen::MatrixXd::Zero(2,2);
    // [個別テスト 1] DfD::_calcMSE: 一致する全要素の誤差は0。
    if (!runCase("個別テスト", 1, "全要素一致", a, a, 0, zero22, 4)) return finish();
    ++individual;
    // [個別テスト 2] DfD::_calcMSE: 複数チャネル・長方形で総和10を全6要素で割る。
    Eigen::MatrixXd b(2,3), c(2,3); b << 1,2,3,4,5,6; c << 0,2,4,2,5,8;
    Eigen::MatrixXd error23(2,3); error23 << 1,0,-1,2,0,-2;
    if (!runCase("個別テスト", 2, "複数チャネル・長方形", b, c, 1.6666666666666667, error23, 6)) return finish();
    ++individual;
    // [個別テスト 3] DfD::_calcMSE: 1要素の差-3を二乗する。
    Eigen::MatrixXd singleA(1,1), singleB(1,1); singleA << 2; singleB << 5;
    Eigen::MatrixXd error11(1,1); error11 << -3;
    if (!runCase("個別テスト", 3, "1要素", singleA, singleB, 9, error11, 1)) return finish();
    ++individual;
    // [個別テスト 4] DfD::_calcMSE: 小数差を整数へ丸めずに二乗する。
    Eigen::MatrixXd fractions(1,2), base(1,2); fractions << 1.5,2.5; base << 1,2;
    if (!runCase("個別テスト", 4, "小数の差", fractions, base, 0.25, Eigen::MatrixXd::Constant(1,2,0.5), 2)) return finish();
    ++individual;
    // [個別テスト 5] DfD::_calcMSE: 全要素0でも有限な誤差0を返す。
    const Eigen::MatrixXd zeros = Eigen::MatrixXd::Zero(1,2);
    if (!runCase("個別テスト", 5, "全要素0", zeros, zeros, 0, Eigen::MatrixXd::Zero(1,2), 2)) return finish();
    ++individual;
    // [個別テスト 6] DfD::_calcMSE: 値域の両端をそのまま比較する。
    Eigen::MatrixXd ends(1,2); ends << 0,255;
    if (!runCase("個別テスト", 6, "値域の両端", ends, ends, 0, Eigen::MatrixXd::Zero(1,2), 2)) return finish();
    ++individual;
    // [個別テスト 7] DfD::_calcMSE: 対象1画素の全チャネル・全画像も同じ要素数で割る。
    Eigen::MatrixXd focalPixels(2,2); focalPixels << 1,0,2,4;
    Eigen::MatrixXd error22(2,2); error22 << 0,2,1,0;
    if (!runCase("個別テスト", 7, "対象画素1点", a, focalPixels, 1.25, error22, 4)) return finish();
    ++individual;
    // [個別テスト 8] DfD::_calcMSE: 正規化せず、最大差255の二乗65025を返す。
    Eigen::MatrixXd opposite(1,2); opposite << 255,0;
    Eigen::MatrixXd error12(1,2); error12 << -255,255;
    if (!runCase("個別テスト", 8, "値域の最大差", ends, opposite, 65025, error12, 2)) return finish();
    ++individual;

    // [統合テスト 1] DfD::_calcMSE・DfD::FocalStack: 実クラスの連結画像を直接比較する。
    Eigen::Tensor<double,4> images(2,2,1,2); images.setValues({{{{1,2}},{{3,4}}},{{{5,6}},{{7,8}}}});
    Eigen::VectorXd focusDistance(2); focusDistance << 1,2;
    DfD::FocalStack stack(images, 0.05, focusDistance, 0.01, 0.000005);
    const DfD::FocalStack original = stack;
    Eigen::MatrixXd expectedAll(2,4), blurStack(2,4);
    expectedAll << 1,2,5,6,3,4,7,8;
    blurStack << 1,3,5,7,2,4,6,8;
    std::cout << "\n統合入力 img(K,C,H,W)=(2,2,1,2):\n" << images
              << "\nfocalLength: " << stack.focalLength << "\nfocusDistance:\n" << stack.focusDistance
              << "\napertureDiameter: " << stack.apertureDiameter << "\npixelSize: " << stack.pixelSize
              << "\nimageHeight: " << stack.imageHeight << "、imageWidth: " << stack.imageWidth
              << "\n期待allImg:\n" << expectedAll << "\n実際allImg:\n" << stack.allImg << '\n';
    Eigen::MatrixXd error24(2,4); error24 << 0,1,0,1,-1,0,-1,0;
    const bool msePassed = runCase("統合テスト", 1, "実FocalStackのallImg", blurStack, stack.allImg, 0.5, error24, 8);
    bool unchanged = stack.img.dimensions() == original.img.dimensions() &&
        (stack.allImg.array() == original.allImg.array()).all() &&
        (stack.focusDistance.array() == original.focusDistance.array()).all() &&
        stack.focalLength == original.focalLength && stack.apertureDiameter == original.apertureDiameter &&
        stack.pixelSize == original.pixelSize && stack.imageHeight == original.imageHeight && stack.imageWidth == original.imageWidth;
    for (Eigen::Index i = 0; i < stack.img.size(); ++i) {
        if (stack.img.data()[i] != original.img.data()[i]) unchanged = false;
    }
    const bool connected = stack.allImg.rows() == 2 && stack.allImg.cols() == 4 &&
        (stack.allImg.array() == expectedAll.array()).all();
    std::cout << "全プロパティ保持・連結順の確認: " << (unchanged && connected ? "合格" : "不合格") << '\n';
    if (msePassed && unchanged && connected) ++integration;
    return finish();
}
