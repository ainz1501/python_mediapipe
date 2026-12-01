#include "depthFromDefocus.hpp"

#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <type_traits>

namespace {
constexpr double tolerance = 1e-4;

// 表示と比較の共通処理。実関数へ直接入力し、実装を差し替えない。
bool runCase(int number, const char* name, const Eigen::Tensor<double, 3>& dataCost,
             const Eigen::MatrixXi& labelMap, double weight, double expected,
             double expectedDataTerm, double expectedSmoothnessTerm) {
    std::cout << "\n[個別テスト " << number << "] " << name
              << "\n対象関数: DfD::_calcTotalCost\n"
              << "概要: 指定ラベルのデータ項と右・下の平滑化項の総和を確認\n"
              << "入力 dataCost (K,H,W): (" << dataCost.dimension(0) << ','
              << dataCost.dimension(1) << ',' << dataCost.dimension(2) << ")\n";
    for (Eigen::Index k = 0; k < dataCost.dimension(0); ++k) {
        Eigen::Tensor<double, 2> matrix = dataCost.chip(k, 0);
        std::cout << "K=" << k << '\n' << matrix << '\n';
    }
    std::cout << "入力 labelMap:\n" << labelMap
              << "\n入力 smoothnessWeight: " << weight
              << "\n実行したコード: auto [totalCost, dataTerm, smoothnessTerm] = DfD::_calcTotalCost(dataCost, labelMap, weight);\n"
              << "期待条件: 3要素ともdouble型、絶対誤差1e-4以下、入力保持\n"
              << "返却順: (totalCost, dataTerm, 重みを掛ける前のsmoothnessTerm)\n"
              << "期待出力: (" << expected << ", " << expectedDataTerm
              << ", " << expectedSmoothnessTerm << ")\n";

    // 入力準備済みの実配列を渡し、丸めずに既知のスカラー出力と比較する。
    const Eigen::Tensor<double, 3> originalCost = dataCost;
    const Eigen::MatrixXi originalLabels = labelMap;
    auto [actual, dataTerm, smoothnessTerm] = DfD::_calcTotalCost(dataCost, labelMap, weight);
    static_assert(std::is_same_v<decltype(actual), double>);
    static_assert(std::is_same_v<decltype(dataTerm), double>);
    static_assert(std::is_same_v<decltype(smoothnessTerm), double>);
    const double error = std::abs(actual - expected);
    const double dataTermError = std::abs(dataTerm - expectedDataTerm);
    const double smoothnessTermError = std::abs(smoothnessTerm - expectedSmoothnessTerm);

    // 不変条件: コスト配列・ラベルマップのshapeと全要素を保持する。
    bool unchanged = dataCost.dimensions() == originalCost.dimensions() &&
                     labelMap.rows() == originalLabels.rows() && labelMap.cols() == originalLabels.cols() &&
                     (labelMap.array() == originalLabels.array()).all();
    if (dataCost.dimensions() == originalCost.dimensions()) {
        for (Eigen::Index i = 0; i < dataCost.size(); ++i) {
            if (dataCost.data()[i] != originalCost.data()[i]) unchanged = false;
        }
    }
    const bool passed = std::isfinite(actual) && std::isfinite(dataTerm) && std::isfinite(smoothnessTerm) &&
                        error <= tolerance && dataTermError <= tolerance && smoothnessTermError <= tolerance && unchanged;
    std::cout << "実際の出力: (" << actual << ", " << dataTerm << ", " << smoothnessTerm << ")\n"
              << "絶対誤差: (" << error << ", " << dataTermError << ", " << smoothnessTermError << ")\n"
              << "\n許容誤差: " << tolerance
              << "\n入力保持: " << (unchanged ? "合格" : "不合格")
              << "\n期待出力との比較: " << (passed ? "一致" : "不一致")
              << "\n[個別テスト " << number << "] " << (passed ? "合格" : "不合格") << '\n';
    return passed;
}
}  // namespace

int main() {
    std::cout << std::setprecision(17);
    int passedCount = 0;
    auto finish = [&]() {
        std::cout << "\n個別テスト: " << passedCount << "/9件合格\n"
                  << "統合テスト: 0/0件合格（親からの統合はdetermineLabelsByAlphaExpansionTest.cppで実施）\n"
                  << "異常系テスト: 0/0件合格（入力チェック省略の指定）\n"
                  << "全体: " << passedCount << "/9件合格\n";
        if (passedCount < 9) std::cout << "最初の不合格で停止。後続ケースは未実行。\n";
        return passedCount == 9 ? 0 : 1;
    };

    // 共通の既知コストを準備する。各行列は2×2であり、K=2。
    Eigen::Tensor<double, 3> dataCost(2, 2, 2);
    dataCost.setValues({{{1,2},{3,4}},{{4,3},{2,1}}});
    std::array<Eigen::MatrixXi, 5> labels;
    // [個別テスト 1] DfD::_calcTotalCost: 初期ラベル0、データ項10・ラベル差0。
    labels[0] = Eigen::MatrixXi::Zero(2, 2);
    // [個別テスト 2] DfD::_calcTotalCost: 仮置きラベル、データ項6・ラベル差2。
    labels[1].resize(2, 2); labels[1] << 0,0,1,1;
    // [個別テスト 3] DfD::_calcTotalCost: 右・下の4辺を1回ずつ数え、対角を加えない。
    labels[2].resize(2, 2); labels[2] << 0,1,1,0;
    // [個別テスト 4] DfD::_calcTotalCost: 重み0ではデータ項6だけを返す。
    labels[3] = labels[1];
    // [個別テスト 5] DfD::_calcTotalCost: 渡された重み0.5を使用し、7を返す。
    labels[4] = labels[1];
    const std::array<double, 5> weights = {0.04, 0.04, 0.04, 0.0, 0.5};
    const std::array<double, 5> expected = {10.0, 6.08, 10.16, 6.0, 7.0};
    const std::array<double, 5> expectedDataTerms = {10.0, 6.0, 10.0, 6.0, 6.0};
    const std::array<double, 5> expectedSmoothnessTerms = {0.0, 2.0, 4.0, 2.0, 2.0};
    const std::array<const char*, 5> names = {
        "初期ラベル0", "仮置きラベル", "右・下の4辺を1回ずつ評価", "重み0", "渡された重みを使用"
    };
    for (int i = 0; i < 5; ++i) {
        if (!runCase(i + 1, names[i], dataCost, labels[i], weights[i], expected[i],
                     expectedDataTerms[i], expectedSmoothnessTerms[i])) return finish();
        ++passedCount;
    }

    // [個別テスト 6] DfD::_calcTotalCost: 1画素では隣接項を加算しない。
    Eigen::Tensor<double, 3> singleCost(2, 1, 1); singleCost.setValues({{{2}},{{1}}});
    Eigen::MatrixXi singleLabel(1, 1); singleLabel << 1;
    if (!runCase(6, "1画素の境界処理", singleCost, singleLabel, 0.04, 1.0, 1.0, 0.0)) return finish();
    ++passedCount;

    // [個別テスト 7] DfD::_calcTotalCost: 1行では右隣の1辺だけを加算する。
    Eigen::Tensor<double, 3> rowCost(2, 1, 2); rowCost.setValues({{{1,2}},{{4,3}}});
    Eigen::MatrixXi rowLabels(1, 2); rowLabels << 0,1;
    if (!runCase(7, "1行の右隣だけ", rowCost, rowLabels, 0.5, 4.5, 4.0, 1.0)) return finish();
    ++passedCount;

    // [個別テスト 8] DfD::_calcTotalCost: 1列では下隣の1辺だけを加算する。
    Eigen::Tensor<double, 3> columnCost(2, 2, 1); columnCost.setValues({{{1},{2}},{{4},{3}}});
    Eigen::MatrixXi columnLabels(2, 1); columnLabels << 0,1;
    if (!runCase(8, "1列の下隣だけ", columnCost, columnLabels, 0.5, 4.5, 4.0, 1.0)) return finish();
    ++passedCount;

    // [個別テスト 9] DfD::_calcTotalCost: 負のデータ項-11と絶対ラベル差2を使い、-10を返す。
    Eigen::Tensor<double, 3> negativeCost(3, 1, 2);
    negativeCost.setValues({{{-3,-4}},{{-5,-6}},{{-7,-8}}});
    Eigen::MatrixXi separatedLabels(1, 2); separatedLabels << 0,2;
    if (!runCase(9, "負のデータコストとラベル差2", negativeCost, separatedLabels, 0.5, -10.0, -11.0, 2.0)) return finish();
    ++passedCount;
    return finish();
}
