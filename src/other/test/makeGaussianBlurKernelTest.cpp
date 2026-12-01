#include "depthFromDefocus.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <type_traits>

namespace {
// 実関数の呼び出し方法: 0=全指定、1=両設定省略、2=閾値省略、3=設定変更と明示指定優先。
bool runCase(int number, const char* name, double depth, double aperture,
             int size, int threshold, const Eigen::MatrixXd& expected, int mode = 0,
             bool exact = false) {
    std::cout << "\n[個別テスト " << number << "] " << name
              << "\n対象関数: DfD::_makeGaussianBlurKernel\n概要: 半径・閾値の分岐と正規化カーネルを確認\n"
              << "入力 depth: " << depth << "、focalLength: 0.5、focusDistance: 1、apertureDiameter: " << aperture
              << "、pixelSize: 0.125\n入力 maxKernelSize: " << size << "、minBlurRadius: " << threshold
              << "\n呼出し方法: " << mode << "（0=全指定、1=両設定省略、2=閾値省略、3=変更した既定値）\n"
              << "実行したコード: "
              << (mode == 1 || mode == 3 ? "DfD::_makeGaussianBlurKernel(depth,0.5,1.0,aperture,0.125);" :
                  mode == 2 ? "DfD::_makeGaussianBlurKernel(depth,0.5,1.0,aperture,0.125,size);" :
                              "DfD::_makeGaussianBlurKernel(depth,0.5,1.0,aperture,0.125,size,threshold);")
              << "\n期待条件: MatrixXd、指定shape、有限・非負・総和1、上下左右対称、中心最大、"
                 "rtol=0・atol=1e-4、ボケなしは完全一致\n";
    // 入力を実関数へ直接渡し、設定省略時には公開設定変数を通常の方法で参照する。
    const auto [actual, b, sigma, beforeBlurKernel] = mode == 1 || mode == 3 ? DfD::_makeGaussianBlurKernel(depth,0.5,1.0,aperture,0.125) :
        mode == 2 ? DfD::_makeGaussianBlurKernel(depth,0.5,1.0,aperture,0.125,size) :
                    DfD::_makeGaussianBlurKernel(depth,0.5,1.0,aperture,0.125,size,threshold);
    static_assert(std::is_same_v<std::remove_cv_t<decltype(actual)>, Eigen::MatrixXd>);
    static_assert(std::is_same_v<std::remove_cv_t<decltype(b)>, double>);
    static_assert(std::is_same_v<std::remove_cv_t<decltype(sigma)>, double>);
    static_assert(std::is_same_v<std::remove_cv_t<decltype(beforeBlurKernel)>, Eigen::MatrixXd>);
    // 光学式から独立に用意した固定期待値と追加出力を比較する。
    const double expectedB[] = {0,0,0.25,0.5,0.75,0.25,0.5,0.5,0.499999995,0.500000005,5e-201,5e199,0.25,0.25};
    const double expectedSigma[] = {0,0,1,2,3,1,2,2,1.99999998,2.00000002,2e-200,2e200,1,1};
    bool passed = actual.rows() == size && actual.cols() == size &&
        std::isfinite(b) && std::isfinite(sigma) && beforeBlurKernel.allFinite() && b >= 0 && sigma >= 0 &&
        std::abs(b - expectedB[number-1]) <= 1e-4 &&
        std::abs(sigma - expectedSigma[number-1]) <= 1e-4 && beforeBlurKernel.rows() == size && beforeBlurKernel.cols() == size;
    if (passed) {
        passed = (beforeBlurKernel.array() >= 0).all() && beforeBlurKernel(size/2,size/2) == 1 &&
            ((actual - beforeBlurKernel / beforeBlurKernel.sum()).array().abs() <= 1e-4).all();
        if (expected.size() > 0) {
            const Eigen::MatrixXd expectedBefore = expected / expected(size/2,size/2);
            std::cout << "期待出力 beforeBlurKernel:\n" << expectedBefore << '\n';
            passed = passed && ((beforeBlurKernel - expectedBefore).array().abs() <= 1e-4).all();
        }
    }
    if (depth != 1) passed = passed && b > 0 && sigma > 0;
    std::cout << "期待出力 b: " << expectedB[number-1] << "、sigma: " << expectedSigma[number-1] << "、正規化前中心値: 1"
              << "\n実際の出力 b: " << b << "、sigma: " << sigma << "\n実際の出力 beforeBlurKernel:\n" << beforeBlurKernel << '\n';
    if (passed) {
        passed = actual.allFinite() && (actual.array() >= 0).all() && std::abs(actual.sum()-1) <= 1e-4;
        const double center = actual(size/2,size/2);
        for (Eigen::Index y = 0; y < size; ++y) {
            for (Eigen::Index x = 0; x < size; ++x) {
                if (std::abs(actual(y,x)-actual(size-1-y,x)) > 1e-4 ||
                    std::abs(actual(y,x)-actual(y,size-1-x)) > 1e-4 || actual(y,x) > center+1e-4) passed = false;
            }
        }
    }
    // 17×17の既定shape確認では不変条件だけを確認し、固定既知値と区別する。
    if (expected.size() > 0) {
        std::cout << "期待出力 blurKernel:\n" << expected << '\n';
        if (actual.rows() != expected.rows() || actual.cols() != expected.cols()) passed = false;
        else if (exact ? !(actual.array() == expected.array()).all() :
                         !((actual-expected).array().abs() <= 1e-4).all()) passed = false;
    } else std::cout << "期待出力: shape(17,17)、総和1、有限・非負・対称・中心最大\n";
    std::cout << "実際の出力 blurKernel:\n" << actual << "\n実際のshape: (" << actual.rows() << ','
              << actual.cols() << ")、総和: " << actual.sum() << '\n';
    // 設定変更時にも明示指定が優先されることを実関数で確認する。
    if (mode == 3) {
        const auto [explicitKernel, explicitB, explicitSigma, explicitBefore] = DfD::_makeGaussianBlurKernel(depth,0.5,1.0,aperture,0.125,1,2);
        const bool explicitPassed = explicitKernel.rows() == 1 && explicitKernel.cols() == 1 && explicitKernel(0,0) == 1 && explicitB == 0.25 && explicitSigma == 1 && explicitBefore.rows() == 1 && explicitBefore.cols() == 1 && explicitBefore(0,0) == 1;
        std::cout << "追加入力 maxKernelSize=1、minBlurRadius=2（明示指定）\n"
                  << "実行したコード: DfD::_makeGaussianBlurKernel(depth,0.5,1.0,aperture,0.125,1,2);\n"
                  << "期待出力: [1]、b=0.25、sigma=1、beforeBlurKernel=[1]\n実際の出力:\n" << explicitKernel
                  << "\nb: " << explicitB << "、sigma: " << explicitSigma << "\nbeforeBlurKernel:\n" << explicitBefore << '\n';
        passed = passed && explicitPassed;
    }
    std::cout << "期待出力との比較: " << (passed ? "一致" : "不一致")
              << "\n[個別テスト " << number << "] " << (passed ? "合格" : "不合格") << '\n';
    return passed;
}
}

int main() {
    std::cout << std::setprecision(17);
    int individual = 0, integration = 0;
    auto finish = [&]() {
        std::cout << "\n個別テスト: " << individual << "/14件合格\n統合テスト: " << integration
                  << "/2件合格\n異常系テスト: 0/0件（入力チェック省略）\n全体: " << individual+integration << "/16件合格\n";
        if (individual+integration < 16) std::cout << "最初の不合格で停止。後続ケースは未実行。\n";
        return individual == 14 && integration == 2 ? 0 : 1;
    };
    Eigen::MatrixXd delta = Eigen::MatrixXd::Zero(3,3); delta(1,1) = 1;
    Eigen::MatrixXd sigma1(3,3), sigma2(3,3), sigma3(3,3);
    // 仕様書の独立Decimal計算（60桁）による固定期待値を使用する。
    sigma1 << 0.0751136079541115,0.12384140315297397,0.0751136079541115,
              0.12384140315297397,0.2041799555716581,0.12384140315297397,
              0.0751136079541115,0.12384140315297397,0.0751136079541115;
    sigma2 << 0.10186806441981629,0.11543163961422663,0.10186806441981629,
              0.11543163961422663,0.1308011838638283,0.11543163961422663,
              0.10186806441981629,0.11543163961422663,0.10186806441981629;
    sigma3 << 0.10699730205096371,0.11310981661256508,0.10699730205096371,
              0.11310981661256508,0.11957152534588486,0.11310981661256508,
              0.10699730205096371,0.11310981661256508,0.10699730205096371;
    // [個別テスト 1] DfD::_makeGaussianBlurKernel: 合焦時は中心1。
    if (!runCase(1,"合焦",1,1,3,2,delta,0,true)) return finish(); ++individual;
    // [個別テスト 2] DfD::_makeGaussianBlurKernel: 閾値0でも半径0は中心1。
    if (!runCase(2,"合焦・閾値0",1,1,3,0,delta,0,true)) return finish(); ++individual;
    // [個別テスト 3] DfD::_makeGaussianBlurKernel: 正の半径が閾値未満。
    if (!runCase(3,"半径1・閾値2",2,0.5,3,2,delta,0,true)) return finish(); ++individual;
    // [個別テスト 4] DfD::_makeGaussianBlurKernel: 閾値等値はGaussian計算。
    if (!runCase(4,"半径2・閾値2",2,1,3,2,sigma2)) return finish(); ++individual;
    // [個別テスト 5] DfD::_makeGaussianBlurKernel: 閾値超過は半径3のGaussian。
    if (!runCase(5,"半径3・閾値2",2,1.5,3,2,sigma3)) return finish(); ++individual;
    // [個別テスト 6] DfD::_makeGaussianBlurKernel: 閾値0で正の半径1を使用。
    if (!runCase(6,"半径1・閾値0",2,0.5,3,0,sigma1)) return finish(); ++individual;
    // [個別テスト 7] DfD::_makeGaussianBlurKernel: サイズ1は正規化後1。
    if (!runCase(7,"サイズ1",2,1,1,2,Eigen::MatrixXd::Ones(1,1),0,true)) return finish(); ++individual;
    // [個別テスト 8] DfD::_makeGaussianBlurKernel: 既定17のshapeと不変条件。
    if (!runCase(8,"既定設定",2,1,17,2,Eigen::MatrixXd(),1)) return finish(); ++individual;
    // [個別テスト 9] DfD::_makeGaussianBlurKernel: 閾値直前は中心1。
    if (!runCase(9,"閾値直前",2,0.99999999,3,2,delta,0,true)) return finish(); ++individual;
    // [個別テスト 10] DfD::_makeGaussianBlurKernel: 閾値直後はGaussian。
    if (!runCase(10,"閾値直後",2,1.00000001,3,2,sigma2)) return finish(); ++individual;
    // [個別テスト 11] DfD::_makeGaussianBlurKernel: 極小半径でも中心の有限性を保持。
    if (!runCase(11,"極小開口径",2,1e-200,3,0,delta,0,true)) return finish(); ++individual;
    // [個別テスト 12] DfD::_makeGaussianBlurKernel: 極大半径は3×3で一様な既知値。
    if (!runCase(12,"極大開口径",2,1e200,3,0,Eigen::MatrixXd::Constant(3,3,1.0/9))) return finish(); ++individual;
    // [個別テスト 13] DfD::_makeGaussianBlurKernel: 閾値だけ省略した既定2。
    if (!runCase(13,"閾値省略",2,0.5,3,2,delta,2,true)) return finish(); ++individual;
    // [個別テスト 14] DfD::_makeGaussianBlurKernel: 別ファイルからの設定変更と明示指定の優先。
    const int savedSize = DfD::DfDDefaults::maxKernelSize, savedMin = DfD::DfDDefaults::minBlurRadius;
    DfD::DfDDefaults::maxKernelSize = 3; DfD::DfDDefaults::minBlurRadius = 0;
    const bool runtimePassed = runCase(14,"実行中の既定値変更",2,0.5,3,0,sigma1,3);
    DfD::DfDDefaults::maxKernelSize = savedSize; DfD::DfDDefaults::minBlurRadius = savedMin;
    if (!runtimePassed) return finish(); ++individual;

    Eigen::Tensor<double,3> image(1,3,3); image.setValues({{{1,2,3},{4,5,6},{7,8,9}}});
    // [統合テスト 1] DfD::_makeGaussianBlurKernel・DfD::_calcBlurPixel: 合焦カーネルで中央値5。
    // [統合テスト 2] DfD::_makeGaussianBlurKernel・DfD::_calcBlurPixel: sigma=2の実Gaussianで中央値5。
    for (int number = 1; number <= 2; ++number) {
        const double depth = number == 1 ? 1.0 : 2.0;
        const auto kernel = std::get<0>(DfD::_makeGaussianBlurKernel(depth,0.5,1,1,0.125,3,2));
        const auto pixel = DfD::_calcBlurPixel(image,kernel,1,1);
        const bool passed = pixel.size() == 1 && pixel.allFinite() && std::abs(pixel(0)-5) <= 1e-4;
        std::cout << "\n[統合テスト " << number << "] 実生成カーネルによる中央画素\n"
                  << "対象関数: DfD::_makeGaussianBlurKernel、DfD::_calcBlurPixel\n概要: 合焦・sigma=2の生成カーネルを実画素計算へ接続\n"
                  << "入力 depth: " << depth << "、focalLength=0.5、focusDistance=1、apertureDiameter=1、pixelSize=0.125、maxKernelSize=3、minBlurRadius=2\n"
                  << "入力 AIFImage(1,3,3):\n" << image << "\n入力 x=1、y=1\n"
                  << "実行したコード: DfD::_makeGaussianBlurKernel(depth,0.5,1,1,0.125,3,2); DfD::_calcBlurPixel(image,kernel,1,1);\n"
                  << "期待条件: VectorXd・1要素、有限、絶対誤差1e-4以下\n期待出力: [5]\n実際の出力:\n" << pixel
                  << "\n生成されたカーネル:\n" << kernel << "\n期待出力との比較: " << (passed ? "一致" : "不一致")
                  << "\n[統合テスト " << number << "] " << (passed ? "合格" : "不合格") << '\n';
        if (!passed) return finish(); ++integration;
    }
    return finish();
}
