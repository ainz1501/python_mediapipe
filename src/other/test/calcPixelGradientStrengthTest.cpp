#include "depthFromDefocus.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <type_traits>

namespace {
constexpr double tolerance = 1e-4;
using Tensor = Eigen::Tensor<double, 3>;

// 表示専用: 空間構造を保ったまま、チャネル別の行列を表示する。
void printTensor(const char* label, const Tensor& tensor) {
    std::cout << label << " (C,H,W)=(" << tensor.dimension(0) << ','
              << tensor.dimension(1) << ',' << tensor.dimension(2) << ")\n";
    for (Eigen::Index c = 0; c < tensor.dimension(0); ++c) {
        Eigen::Tensor<double, 2> matrix = tensor.chip(c, 0);
        std::cout << "C=" << c << '\n' << matrix << '\n';
    }
}

// 比較専用: 型・shape・有限性と、丸めない絶対誤差を確認する。
bool compareMatrix(const char* label, const Eigen::MatrixXd& actual,
                   const Eigen::MatrixXd& expected) {
    std::cout << label << " 期待出力:\n" << expected
              << "\n実際の出力:\n" << actual << '\n';
    if (actual.rows() != expected.rows() || actual.cols() != expected.cols()) {
        std::cout << "不一致: shape不一致、不合格\n";
        return false;
    }
    Eigen::MatrixXd error = (actual - expected).cwiseAbs();
    const bool passed = actual.allFinite() && error.maxCoeff() <= tolerance;
    std::cout << "絶対誤差:\n" << error << "\n最大絶対誤差: " << error.maxCoeff()
              << "\n許容誤差: " << tolerance << '\n'
              << (passed ? "一致、合格\n" : "不一致、不合格\n");
    return passed;
}

bool compareTensor(const char* label, const Tensor& actual, const Tensor& expected) {
    printTensor(label, actual);
    if (actual.dimensions() != expected.dimensions()) {
        printTensor("期待出力", expected);
        std::cout << "不一致: shape不一致、不合格\n";
        return false;
    }
    bool passed = true;
    for (Eigen::Index c = 0; c < expected.dimension(0); ++c) {
        Eigen::MatrixXd a(expected.dimension(1), expected.dimension(2));
        Eigen::MatrixXd e(expected.dimension(1), expected.dimension(2));
        for (Eigen::Index y = 0; y < a.rows(); ++y) {
            for (Eigen::Index x = 0; x < a.cols(); ++x) {
                a(y, x) = actual(c, y, x);
                e(y, x) = expected(c, y, x);
            }
        }
        if (!compareMatrix(label, a, e)) passed = false;
    }
    return passed;
}

// 各ケースの共通実行・比較。実関数をそのまま呼び、入出力を書き換えない。
bool runCase(int number, const char* name, const Tensor& input,
             const Tensor& expectedX, const Tensor& expectedY,
             const Eigen::MatrixXd& expectedS) {
    std::cout << "\n[個別テスト " << number << "] " << name
              << "\n対象関数: DfD::_calcPixelGradientStrength\n"
              << "概要: Sobel勾配、チャネル別強度、L2統合を既知出力と比較\n"
              << "実行したコード: auto [pixelGradientStrength, S, channelGradientStrength, "
                 "gradientX, gradientY] = DfD::_calcPixelGradientStrength(input);\n"
              << "期待条件: 中間値の絶対誤差1e-4以下、指数変換値は同じH×W・有限・0より大きく1以下\n";
    printTensor("入力", input);
    const Tensor originalInput = input;
    auto [pixelGradientStrength, S, channelGradientStrength, gradientX, gradientY] =
        DfD::_calcPixelGradientStrength(input);
    static_assert(std::is_same_v<decltype(pixelGradientStrength), Eigen::MatrixXd>);
    static_assert(std::is_same_v<decltype(S), Eigen::MatrixXd>);
    static_assert(std::is_same_v<decltype(channelGradientStrength), Tensor>);
    static_assert(std::is_same_v<decltype(gradientX), Tensor>);
    static_assert(std::is_same_v<decltype(gradientY), Tensor>);

    // 入力準備に使った固定勾配の既知値から、チャネル別強度の期待値だけを計算する。
    Tensor expectedStrength(expectedX.dimensions());
    for (Eigen::Index i = 0; i < expectedX.size(); ++i) {
        expectedStrength.data()[i] = std::sqrt(
            expectedX.data()[i] * expectedX.data()[i] +
            expectedY.data()[i] * expectedY.data()[i]);
    }
    bool passed = compareTensor("gradientX", gradientX, expectedX);
    if (!compareTensor("gradientY", gradientY, expectedY)) passed = false;
    if (!compareTensor("channelGradientStrength", channelGradientStrength, expectedStrength)) passed = false;
    if (!compareMatrix("S", S, expectedS)) passed = false;

    // 不変条件: 指数変換値の値域・shape・有限性と入力保持を確認する。
    const bool validPixel = pixelGradientStrength.rows() == input.dimension(1) &&
        pixelGradientStrength.cols() == input.dimension(2) &&
        pixelGradientStrength.allFinite() &&
        (pixelGradientStrength.array() > 0.0).all() &&
        (pixelGradientStrength.array() <= 1.0).all();
    bool unchanged = true;
    bool validStrength = true;
    for (Eigen::Index i = 0; i < input.size(); ++i) {
        if (input.data()[i] != originalInput.data()[i]) unchanged = false;
    }
    for (Eigen::Index i = 0; i < channelGradientStrength.size(); ++i) {
        const double value = channelGradientStrength.data()[i];
        if (!std::isfinite(value) || value < 0.0) validStrength = false;
    }
    std::cout << "pixelGradientStrengthの期待出力: H×W、全要素が有限かつ(0,1]"
              << "\n実際の出力:\n" << pixelGradientStrength << '\n'
              << "値域等の期待条件との比較: " << (validPixel ? "一致" : "不一致") << '\n'
              << "入力保持: " << (unchanged ? "合格" : "不合格") << '\n'
              << "チャネル別強度の有限性・非負性: " << (validStrength ? "合格" : "不合格") << '\n';
    passed = passed && validPixel && unchanged && validStrength && (S.array() >= 0.0).all();
    std::cout << "[個別テスト " << number << "] " << (passed ? "合格" : "不合格") << '\n';
    return passed;
}
}  // namespace

int main() {
    std::cout << std::setprecision(17);
    int individualPassed = 0;
    int integrationPassed = 0;
    // 最初の失敗で停止する。未実行ケースも分母へ含める。
    auto finish = [&]() {
        std::cout << "\n個別テスト: " << individualPassed << "/6件合格\n"
                  << "統合テスト: " << integrationPassed << "/1件合格\n"
                  << "異常系テスト: 0/0件合格（入力チェック省略の指定）\n"
                  << "全体: " << individualPassed + integrationPassed << "/7件合格\n";
        if (individualPassed + integrationPassed < 7) {
            std::cout << "最初の不合格で停止。後続ケースは未実行。\n";
        }
        return individualPassed == 6 && integrationPassed == 1 ? 0 : 1;
    };

    // [個別テスト 1] DfD::_calcPixelGradientStrength: 仕様書の3チャネル3×3既知画像。
    // 入力は実関数の呼び出し前に255で割り、期待勾配は固定の整数分子から準備する。
    Tensor image(3, 3, 3), expectedX(3, 3, 3), expectedY(3, 3, 3);
    image.setValues({{{22,198,167},{112,110,219},{22,178,51}},
                     {{24,134,249},{188,194,183},{201,131,32}},
                     {{214,115,128},{94,46,237},{200,164,103}}});
    Tensor normalizedImage = image / 255.0;
    expectedX.setValues({{{506,397,-506},{596,388,-596},{466,165,-466}},
                         {{462,445,-462},{653,46,-653},{456,-343,-456}},
                         {{276,-29,-276},{371,103,-371},{374,-51,-374}}});
    expectedY.setValues({{{334,551,548},{-20,-156,-252},{-334,-551,-548}},
                         {{570,759,560},{351,-46,-437},{-570,-759,-560}},
                         {{234,423,520},{21,59,-1},{-234,-423,-520}}});
    expectedX = expectedX / 255.0;
    expectedY = expectedY / 255.0;
    Eigen::MatrixXd expectedS(3, 3);
    expectedS << 1036868,1415086,1429960,1043308,193202,1173740,1056180,1206086,1449272;
    expectedS = expectedS.array().sqrt().matrix() / 255.0;
    if (!runCase(1, "仕様書の3チャネル3×3既知画像", normalizedImage, expectedX, expectedY, expectedS)) return finish();
    ++individualPassed;

    // [個別テスト 2] DfD::_calcPixelGradientStrength: 2チャネルのゼロ画像は勾配0。
    Tensor zero(2, 2, 3); zero.setZero();
    if (!runCase(2, "2チャネルのゼロ画像", zero, zero, zero, Eigen::MatrixXd::Zero(2, 3))) return finish();
    ++individualPassed;

    // [個別テスト 3] DfD::_calcPixelGradientStrength: 1画素では中心係数0、画像外0。
    Tensor single(1, 1, 1), singleZero(1, 1, 1);
    single.setConstant(1.0); singleZero.setZero();
    if (!runCase(3, "1画素画像", single, singleZero, singleZero, Eigen::MatrixXd::Zero(1, 1))) return finish();
    ++individualPassed;

    // [個別テスト 4] DfD::_calcPixelGradientStrength: 1行2列の水平勾配と端点。
    Tensor row(1, 1, 2), rowX(1, 1, 2), rowY(1, 1, 2);
    row.setValues({{{0,1}}}); rowX.setValues({{{2,0}}}); rowY.setZero();
    Eigen::MatrixXd rowS(1, 2); rowS << 2, 0;
    if (!runCase(4, "1行2列の水平勾配", row, rowX, rowY, rowS)) return finish();
    ++individualPassed;

    // [個別テスト 5] DfD::_calcPixelGradientStrength: 2行1列の垂直勾配と端点。
    Tensor column(1, 2, 1), columnX(1, 2, 1), columnY(1, 2, 1);
    column.setValues({{{0},{1}}}); columnX.setZero(); columnY.setValues({{{2},{0}}});
    Eigen::MatrixXd columnS(2, 1); columnS << 2, 0;
    if (!runCase(5, "2行1列の垂直勾配", column, columnX, columnY, columnS)) return finish();
    ++individualPassed;

    // [個別テスト 6] DfD::_calcPixelGradientStrength: 2チャネルの符号とL2統合。
    Tensor channels(2, 1, 2), channelsX(2, 1, 2), channelsY(2, 1, 2);
    channels.setValues({{{0,1}},{{1,0}}});
    channelsX.setValues({{{2,0}},{{0,-2}}}); channelsY.setZero();
    Eigen::MatrixXd channelsS(1, 2); channelsS << 2, 2;
    if (!runCase(6, "2チャネルの勾配符号とL2統合", channels, channelsX, channelsY, channelsS)) return finish();
    ++individualPassed;

    // [統合テスト 1] DfD::_calcPixelGradientStrength・DfD::_calcGaussianWeightedSharpness: 実関数同士を接続。
    // 1画素画像の勾配0からexp(-S)=1を得て、既定mu=13の中心重みと比較する。
    std::cout << "\n[統合テスト 1] 勾配計算とGaussian集約の接続\n"
              << "対象関数: DfD::_calcPixelGradientStrength、DfD::_calcGaussianWeightedSharpness\n"
              << "概要: 勾配0の1画素画像を既定mu=13で集約\n入力: (C,H,W)=(1,1,1)、値1\n"
              << "実行したコード: DfD::_calcPixelGradientStrength(single); "
                 "DfD::_calcGaussianWeightedSharpness(pixel);\n"
              << "期待条件: 中心重み、重み53×53、絶対誤差1e-4以下\n";
    auto [pixel, S, strength, gx, gy] = DfD::_calcPixelGradientStrength(single);
    auto [sharpness, weight] = DfD::_calcGaussianWeightedSharpness(pixel);
    Eigen::MatrixXd expectedCost(1, 1); expectedCost << 0.0010249605261629328;
    bool integrated = compareMatrix("sharpness", sharpness, expectedCost);
    integrated = integrated && weight.rows() == 53 && weight.cols() == 53 && weight.allFinite();
    std::cout << "gaussianWeightの期待出力: 53×53、中心0.0010249605261629328\n"
              << "実際のshape: " << weight.rows() << "×" << weight.cols() << '\n';
    if (weight.rows() == 53 && weight.cols() == 53) {
        std::cout << "実際の中心: " << weight(26, 26) << '\n';
        integrated = integrated && std::abs(weight(26, 26) - expectedCost(0, 0)) <= tolerance;
    }
    std::cout << "[統合テスト 1] " << (integrated ? "一致、合格" : "不一致、不合格") << '\n';
    if (integrated) ++integrationPassed;
    return finish();
}
