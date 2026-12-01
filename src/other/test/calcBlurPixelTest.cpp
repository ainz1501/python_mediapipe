#include "depthFromDefocus.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <type_traits>

namespace {
// 実関数の出力を固定期待ベクトルと比較する共通の表示・検証処理。
bool runCase(int number, const char* name, const Eigen::Tensor<double, 3>& image,
             const Eigen::MatrixXd& kernel, Eigen::Index x, Eigen::Index y,
             const Eigen::VectorXd& expected) {
    std::cout << "\n[個別テスト " << number << "] " << name
              << "\n対象関数: DfD::_calcBlurPixel\n概要: 指定座標のチャネル別積和を固定期待値と比較\n"
              << "入力 AIFImage(C,H,W): (" << image.dimension(0) << ',' << image.dimension(1)
              << ',' << image.dimension(2) << ")\n";
    for (Eigen::Index c = 0; c < image.dimension(0); ++c) {
        Eigen::Tensor<double, 2> matrix = image.chip(c, 0);
        std::cout << "C=" << c << '\n' << matrix << '\n';
    }
    std::cout << "入力 blurKernel:\n" << kernel << "\n入力 x: " << x << "、y: " << y
              << "\n実行したコード: DfD::_calcBlurPixel(image, kernel, x, y);\n"
              << "期待条件: VectorXd、C要素、有限・[0,255]、絶対誤差1e-4以下（相対誤差0）、入力保持\n"
              << "期待出力 blurPixel:\n" << expected << '\n';

    // 実装をそのまま呼び出し、型とshapeを先に確認する。
    const Eigen::Tensor<double, 3> originalImage = image;
    const Eigen::MatrixXd originalKernel = kernel;
    const auto actual = DfD::_calcBlurPixel(image, kernel, x, y);
    static_assert(std::is_same_v<std::remove_cv_t<decltype(actual)>, Eigen::VectorXd>);
    bool passed = actual.size() == image.dimension(0) && actual.size() == expected.size();
    if (passed) {
        for (Eigen::Index c = 0; c < actual.size(); ++c) {
            if (!std::isfinite(actual(c)) || actual(c) < 0 || actual(c) > 255 ||
                std::abs(actual(c) - expected(c)) > 1e-4) passed = false;
        }
    }

    // 不変条件として、入力画像・カーネルのshapeと全要素が保持されることを確認する。
    bool unchanged = image.dimensions() == originalImage.dimensions() &&
        kernel.rows() == originalKernel.rows() && kernel.cols() == originalKernel.cols() &&
        (kernel.array() == originalKernel.array()).all();
    if (image.dimensions() == originalImage.dimensions()) {
        for (Eigen::Index i = 0; i < image.size(); ++i) {
            if (image.data()[i] != originalImage.data()[i]) unchanged = false;
        }
    }
    passed = passed && unchanged;
    std::cout << "実際の出力 blurPixel:\n" << actual
              << "\n入力保持: " << (unchanged ? "合格" : "不合格")
              << "\n期待出力との比較: " << (passed ? "一致" : "不一致")
              << "\n[個別テスト " << number << "] " << (passed ? "合格" : "不合格") << '\n';
    return passed;
}
}  // namespace

int main() {
    std::cout << std::setprecision(17);
    int individual = 0, integration = 0;
    auto finish = [&]() {
        std::cout << "\n個別テスト: " << individual << "/10件合格\n統合テスト: " << integration
                  << "/1件合格\n異常系テスト: 0/0件（入力チェック省略）\n全体: "
                  << individual + integration << "/11件合格\n";
        if (individual + integration < 11) std::cout << "最初の不合格で停止。後続ケースは未実行。\n";
        return individual == 10 && integration == 1 ? 0 : 1;
    };
    Eigen::Tensor<double, 3> image(1,3,3); image.setValues({{{1,2,3},{4,5,6},{7,8,9}}});
    const Eigen::MatrixXd average = Eigen::MatrixXd::Constant(3,3,1.0/9.0);
    Eigen::VectorXd one(1);
    // [個別テスト 1] DfD::_calcBlurPixel: 全9画素の平均を確認する。
    one << 5;
    if (!runCase(1, "中央の平均", image, average, 1, 1, one)) return finish();
    ++individual;
    // [個別テスト 2] DfD::_calcBlurPixel: 左上で画像外を0とし、再正規化しない。
    one << 12.0/9.0;
    if (!runCase(2, "左上の境界", image, average, 0, 0, one)) return finish();
    ++individual;
    // [個別テスト 3] DfD::_calcBlurPixel: 右辺中央の6画素分だけを集計する。
    one << 33.0/9.0;
    if (!runCase(3, "右辺中央の境界", image, average, 2, 1, one)) return finish();
    ++individual;
    Eigen::Tensor<double, 3> channels(2,2,3);
    channels.setValues({{{1,2,3},{4,5,6}},{{10,20,30},{40,50,60}}});
    Eigen::VectorXd two(2); two << 3,30;
    Eigen::MatrixXd asymmetric = Eigen::MatrixXd::Zero(3,3); asymmetric(0,2) = 1;
    // [個別テスト 4] DfD::_calcBlurPixel: 非対称カーネルで軸・座標順と非反転を確認する。
    if (!runCase(4, "長方形・複数チャネル・非対称カーネル", channels, asymmetric, 1, 1, two)) return finish();
    ++individual;
    Eigen::MatrixXd identity(1,1); identity << 1;
    // [個別テスト 5] DfD::_calcBlurPixel: 1×1カーネルが指定座標をそのまま返す。
    if (!runCase(5, "1×1カーネルの座標対応", channels, identity, 2, 0, two)) return finish();
    ++individual;
    Eigen::Tensor<double, 3> high(2,1,1); high.setValues({{{255}},{{100}}});
    Eigen::MatrixXd slightlyHigh(1,1); slightlyHigh << 1.00005;
    two << 255,100.005;
    // [個別テスト 6] DfD::_calcBlurPixel: 集計後の上限処理は255を超えるチャネルだけに行う。
    if (!runCase(6, "上限処理と255未満の値の保持", high, slightlyHigh, 0, 0, two)) return finish();
    ++individual;
    Eigen::Tensor<double, 3> single(1,1,1); single.setConstant(255);
    one << 255;
    // [個別テスト 7] DfD::_calcBlurPixel: 上限ちょうどの値を維持する。
    if (!runCase(7, "255の境界値", single, identity, 0, 0, one)) return finish();
    ++individual;
    Eigen::MatrixXd slightlyLow(1,1); slightlyLow << 0.99995; one << 254.98725;
    // [個別テスト 8] DfD::_calcBlurPixel: 1より小さい許容総和も再正規化しない。
    if (!runCase(8, "1未満の許容総和", single, slightlyLow, 0, 0, one)) return finish();
    ++individual;
    single.setConstant(100); one << 100.0/9.0;
    const Eigen::MatrixXd large = Eigen::MatrixXd::Constant(3,3,1.0/9.0);
    // [個別テスト 9] DfD::_calcBlurPixel: 画像より大きいカーネルでも画像内の寄与だけを足す。
    if (!runCase(9, "画像より大きいカーネル", single, large, 0, 0, one)) return finish();
    ++individual;
    channels.setZero(); two.setZero();
    // [個別テスト 10] DfD::_calcBlurPixel: ゼロ画像を全チャネルで保持する。
    if (!runCase(10, "複数チャネルのゼロ画像", channels, average, 0, 1, two)) return finish();
    ++individual;

    // [統合テスト 1] DfD::_calcBlurPixel・DfD::_calcMSE: 出力を(K,C)へ格納し、転置後の実MSEと比較する。
    Eigen::Tensor<double, 3> source(2,1,1); source.setValues({{{2}},{{6}}});
    Eigen::MatrixXd blurPixels(2,2);
    for (Eigen::Index k = 0; k < 2; ++k) blurPixels.row(k) = DfD::_calcBlurPixel(source, identity, 0, 0).transpose();
    const Eigen::MatrixXd blurStack = blurPixels.transpose();
    Eigen::MatrixXd expectedBlur(2,2), allImg(2,2); expectedBlur << 2,2,6,6; allImg << 2,10,6,14;
    const double mse = std::get<0>(DfD::_calcMSE(blurStack, allImg));
    const bool passed = (blurStack.array() == expectedBlur.array()).all() && std::isfinite(mse) && std::abs(mse - 32) <= 1e-4;
    std::cout << "\n[統合テスト 1] ボケ画素からMSEへの行列接続\n対象関数: DfD::_calcBlurPixel、DfD::_calcMSE\n"
              << "概要: 2画像分の出力を転置して実MSEへ渡す\n入力 AIFImage(C,H,W)=(2,1,1):\n" << source
              << "\n入力 blurKernel:\n" << identity << "\n入力 x=0、y=0、画像枚数K=2\n入力 allImg:\n" << allImg
              << "\n実行したコード: blurPixels.row(k) = DfD::_calcBlurPixel(source, identity, 0, 0).transpose(); "
                 "std::get<0>(DfD::_calcMSE(blurPixels.transpose(), allImg));\n期待条件: 行列は完全一致、MSEは絶対誤差1e-4以内\n"
              << "期待出力 blurStack:\n" << expectedBlur << "\n期待出力 MSE: 32\n実際の出力 blurStack:\n" << blurStack
              << "\n実際の出力 MSE: " << mse << "\n期待出力との比較: " << (passed ? "一致" : "不一致")
              << "\n[統合テスト 1] " << (passed ? "合格" : "不合格") << '\n';
    if (passed) ++integration;
    return finish();
}
