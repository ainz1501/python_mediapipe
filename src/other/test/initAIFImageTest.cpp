#include "depthFromDefocus.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <type_traits>

namespace {
// 実関数へ入力を直接渡し、固定期待画像と比較する表示・比較用の共通処理。
bool runCase(const char* category, int number, const char* name,
             const DfD::FocalStack& stack, const Eigen::Tensor<double, 3>& expected,
             const Eigen::MatrixXi& expectedLabels,
             double smoothnessWeight = 0.04, bool useDefault = true) {
    std::cout << '\n' << '[' << category << ' ' << number << "] " << name
              << "\n対象関数: DfD::_initAIFImage\n概要: 実補助関数によるラベル決定と全チャネルの画素取得を確認\n"
              << "入力 img(K,C,H,W): (" << stack.img.dimension(0) << ',' << stack.img.dimension(1)
              << ',' << stack.img.dimension(2) << ',' << stack.img.dimension(3) << ")\n";
    for (Eigen::Index k = 0; k < stack.img.dimension(0); ++k) {
        Eigen::Tensor<double, 3> image = stack.img.chip(k, 0);
        for (Eigen::Index c = 0; c < image.dimension(0); ++c) {
            Eigen::Tensor<double, 2> matrix = image.chip(c, 0);
            std::cout << "K=" << k << ",C=" << c << '\n' << matrix << '\n';
        }
    }
    std::cout << "入力 focalLength: " << stack.focalLength
              << "\n入力 focusDistance:\n" << stack.focusDistance
              << "\n入力 apertureDiameter: " << stack.apertureDiameter
              << "\n入力 pixelSize: " << stack.pixelSize
              << "\n入力 imageHeight: " << stack.imageHeight << ", imageWidth: " << stack.imageWidth
              << "\n入力 allImg:\n" << stack.allImg
              << "\n入力 smoothnessWeight: " << smoothnessWeight
              << (useDefault ? "（引数を省略）" : "（明示指定）")
              << "\n実行したコード: "
              << (useDefault ? "DfD::_initAIFImage(stack);\n" : "DfD::_initAIFImage(stack, smoothnessWeight);\n")
              << "期待条件: Tensor<double,3>、shape(C,H,W)、有限値・値域[0,255]、"
                 "固定期待値と絶対誤差1e-4以内（相対誤差0）、全入力プロパティ保持、labelMapはMatrixXi・shape(H,W)・範囲[0,K)・固定期待値と完全一致\n";

    // 対象を直接実行する。入力・補助関数・戻り値を差し替えない。
    const DfD::FocalStack original = stack;
    auto [actual, labelMap] = useDefault ? DfD::_initAIFImage(stack) : DfD::_initAIFImage(stack, smoothnessWeight);
    static_assert(std::is_same_v<decltype(actual), Eigen::Tensor<double, 3>>);
    static_assert(std::is_same_v<decltype(labelMap), Eigen::MatrixXi>);

    // 追加出力のshape・ラベル範囲と固定期待値を確認する。
    bool labelsMatch = labelMap.rows() == stack.img.dimension(2) &&
        labelMap.cols() == stack.img.dimension(3) &&
        labelMap.rows() == expectedLabels.rows() && labelMap.cols() == expectedLabels.cols();
    if (labelsMatch) {
        labelsMatch = (labelMap.array() >= 0).all() &&
            (labelMap.array() < stack.img.dimension(0)).all() &&
            (labelMap.array() == expectedLabels.array()).all();
    }
    std::cout << "期待出力 labelMap:\n" << expectedLabels
              << "\n実際の出力 labelMap:\n" << labelMap << '\n';

    // shapeと固定期待値を比較する。出力はチャネルごとに行列で表示する。
    bool passed = actual.dimensions() == expected.dimensions() &&
                  actual.dimension(0) == stack.img.dimension(1) &&
                  actual.dimension(1) == stack.img.dimension(2) &&
                  actual.dimension(2) == stack.img.dimension(3);
    std::cout << "期待shape: (" << expected.dimension(0) << ',' << expected.dimension(1)
              << ',' << expected.dimension(2) << ")\n実際のshape: (" << actual.dimension(0)
              << ',' << actual.dimension(1) << ',' << actual.dimension(2) << ")\n";
    for (Eigen::Index c = 0; c < expected.dimension(0); ++c) {
        Eigen::Tensor<double, 2> matrix = expected.chip(c, 0);
        std::cout << "期待出力 C=" << c << '\n' << matrix << '\n';
    }
    for (Eigen::Index c = 0; c < actual.dimension(0); ++c) {
        Eigen::Tensor<double, 2> matrix = actual.chip(c, 0);
        std::cout << "実際の出力 C=" << c << '\n' << matrix << '\n';
    }
    if (passed) {
        for (Eigen::Index i = 0; i < actual.size(); ++i) {
            const double value = actual.data()[i];
            if (!std::isfinite(value) || value < 0 || value > 255 ||
                std::abs(value - expected.data()[i]) > 1e-4) passed = false;
        }
    }

    // 不変条件: 画像、光学パラメータおよび派生プロパティを全て保持する。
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
    passed = passed && unchanged && labelsMatch;
    std::cout << "入力保持: " << (unchanged ? "合格" : "不合格")
              << "\n期待出力との比較: " << (passed ? "一致" : "不一致")
              << "\n[" << category << ' ' << number << "] " << (passed ? "合格" : "不合格") << '\n';
    return passed;
}
}  // namespace

int main() {
    std::cout << std::setprecision(17);
    int individual = 0, integration = 0;
    auto finish = [&]() {
        std::cout << "\n個別テスト: " << individual << "/3件合格\n統合テスト: " << integration
                  << "/6件合格\n異常系テスト: 0/0件（入力チェック省略）\n全体: "
                  << individual + integration << "/9件合格\n";
        if (individual + integration < 9) std::cout << "最初の不合格で停止。後続ケースは未実行。\n";
        return individual == 3 && integration == 6 ? 0 : 1;
    };
    // [個別テスト 1] DfD::_initAIFImage: 1枚・2チャネルの長方形画像の座標を保持する。
    Eigen::Tensor<double, 4> single(1, 2, 2, 3);
    single.setValues({{{{0,1,2},{3,4,5}},{{10,20,30},{40,50,255}}}});
    Eigen::VectorXd oneFocus(1); oneFocus << 1;
    DfD::FocalStack singleStack(single, 0.05, oneFocus, 0.01, 0.000005);
    Eigen::Tensor<double, 3> singleExpected(2, 2, 3);
    singleExpected.setValues({{{0,1,2},{3,4,5}},{{10,20,30},{40,50,255}}});
    if (!runCase("個別テスト", 1, "1枚の画像の座標・チャネル保持", singleStack, singleExpected, Eigen::MatrixXi::Zero(2, 3))) return finish();
    ++individual;

    // [個別テスト 2] DfD::_initAIFImage: 1画素のSobelは両画像とも0となり、初期ラベル0を維持する。
    Eigen::Tensor<double, 4> tied(2, 1, 1, 1); tied.setValues({{{{10}}},{{{200}}}});
    Eigen::VectorXd twoFocus(2); twoFocus << 1,2;
    DfD::FocalStack tiedStack(tied, 0.05, twoFocus, 0.01, 0.000005);
    Eigen::Tensor<double, 3> tiedExpected(1, 1, 1); tiedExpected.setConstant(10);
    if (!runCase("個別テスト", 2, "コスト同値では先頭画像を維持", tiedStack, tiedExpected, Eigen::MatrixXi::Zero(1, 1))) return finish();
    ++individual;

    // [個別テスト 3] DfD::_initAIFImage: 指定された連番画像と重み0.5で、2つの出力を表示・比較する。
    // 入力準備: (K,C,H,W)=(2,2,3,3)へ、画像・チャネル・行・列の順に1〜36を格納する。
    Eigen::Tensor<double, 4> requestedImages(2, 2, 3, 3);
    requestedImages.setValues({
        {{{1,2,3},{4,5,6},{7,8,9}}, {{10,11,12},{13,14,15},{16,17,18}}},
        {{{19,20,21},{22,23,24},{25,26,27}}, {{28,29,30},{31,32,33},{34,35,36}}}
    });
    DfD::FocalStack requestedStack(requestedImages, 0.05, twoFocus, 0.01, 5e-06);
    // 期待出力: 画像1のコストが全画素で小さく、全ラベル1なら平滑化コストも0となる。
    Eigen::Tensor<double, 3> requestedExpected(2, 3, 3);
    requestedExpected.setValues({
        {{19,20,21},{22,23,24},{25,26,27}},
        {{28,29,30},{31,32,33},{34,35,36}}
    });
    // 実行・比較: 実関数へ重み0.5を明示し、全画素・ラベルと入力保持を共通処理で確認する。
    if (!runCase("個別テスト", 3, "指定入力1〜36・重み0.5の各出力表示",
                 requestedStack, requestedExpected, Eigen::MatrixXi::Ones(3, 3),
                 0.5, false)) return finish();
    ++individual;

    // [統合テスト 1] DfD::_initAIFImage: 実勾配・Gaussian集約・総コスト評価を通じて画像1を採用する。
    Eigen::Tensor<double, 4> bright(2, 1, 1, 2); bright.setValues({{{{0,0}}},{{{255,255}}}});
    DfD::FocalStack brightStack(bright, 0.05, twoFocus, 0.01, 0.000005);
    Eigen::Tensor<double, 3> brightExpected(1, 1, 2); brightExpected.setConstant(255);
    if (!runCase("統合テスト", 1, "ゼロ画像と255画像のラベル選択", brightStack, brightExpected, Eigen::MatrixXi::Ones(1, 2))) return finish();
    ++integration;

    // [統合テスト 2] DfD::_initAIFImage: 既知コストの小さい画像0から全チャネルを取得する。
    Eigen::Tensor<double, 4> images(2, 2, 2, 3);
    images.setValues({{{{0,51,255},{102,153,204}},{{255,204,153},{102,51,0}}},
                      {{{10,20,30},{40,50,60}},{{70,80,90},{100,110,120}}}});
    DfD::FocalStack stack(images, 0.05, twoFocus, 0.01, 0.000005);
    Eigen::Tensor<double, 3> expected(2, 2, 3);
    expected.setValues({{{0,51,255},{102,153,204}},{{255,204,153},{102,51,0}}});
    if (!runCase("統合テスト", 2, "複数画像・複数チャネル・長方形", stack, expected, Eigen::MatrixXi::Zero(2, 3))) return finish();
    ++integration;

    // [統合テスト 3] DfD::_initAIFImage: 左右の鮮明な縞模様を別画像から合成する。
    // 独立Decimal計算（60桁）で左64画素はラベル0、右64画素はラベル1。
    // 初期コスト2.1409022600987074、採用後0.8172926478260714。
    // Gaussian半径26・重み0.04でも領域の改善が境界コストを上回る大きさを用いる。
    Eigen::Tensor<double, 4> regions(2, 1, 1, 128); regions.setZero();
    Eigen::Tensor<double, 3> regionExpected(1, 1, 128); regionExpected.setZero();
    for (Eigen::Index x = 0; x < 64; ++x) {
        const double value = x % 4 >= 2 ? 255.0 : 0.0;
        regions(0, 0, 0, x) = value;
        regions(1, 0, 0, 127 - x) = value;
        regionExpected(0, 0, x) = value;
        regionExpected(0, 0, 127 - x) = value;
    }
    DfD::FocalStack regionStack(regions, 0.05, twoFocus, 0.01, 0.000005);
    Eigen::MatrixXi regionLabels(1, 128);
    regionLabels.leftCols(64).setZero();
    regionLabels.rightCols(64).setOnes();
    if (!runCase("統合テスト", 3, "左右の縞模様を別画像から合成", regionStack, regionExpected, regionLabels)) return finish();
    ++integration;

    // [統合テスト 4] DfD::_initAIFImage: 0.04の明示指定でも省略時と同じ既知画像・ラベルを返す。
    if (!runCase("統合テスト", 4, "重み0.04の明示指定", regionStack, regionExpected, regionLabels, 0.04, false)) return finish();
    ++integration;

    // [統合テスト 5] DfD::_initAIFImage: 重み10では境界コストが改善量を超え、初期ラベルを保持する。
    Eigen::Tensor<double, 3> strongExpected = regions.chip(0, 0);
    if (!runCase("統合テスト", 5, "重み10で領域更新を拒否", regionStack, strongExpected,
                 Eigen::MatrixXi::Zero(1, 128), 10.0, false)) return finish();
    ++integration;

    // [統合テスト 6] DfD::_initAIFImage: 別ファイルの設定変数への代入を、省略時の重みへ反映する。
    // 実関数は差し替えず、公開設定を通常の方法で変更し、実行後に元へ戻す。
    const double savedWeight = DfD::DfDDefaults::smoothnessWeight;
    DfD::DfDDefaults::smoothnessWeight = 10.0;
    const bool runtimePassed = runCase("統合テスト", 6, "実行中に変更した既定重みを使用", regionStack,
                                      strongExpected, Eigen::MatrixXi::Zero(1, 128), 10.0, true);
    DfD::DfDDefaults::smoothnessWeight = savedWeight;
    if (!runtimePassed) return finish();
    ++integration;
    return finish();
}
