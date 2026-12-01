#include "depthFromDefocus.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <type_traits>

namespace {
constexpr double tolerance = 1e-4;

// 表示・比較の共通処理。実関数へ入力を直接渡し、補助関数も置き換えない。
bool runCase(const char* category, int number, const char* name,
             const Eigen::Tensor<double, 3>& dataCost, double weight,
             const Eigen::MatrixXi& expected, double expectedInitial, double expectedFinal) {
    std::cout << '\n' << '[' << category << ' ' << number << "] " << name
              << "\n対象関数: DfD::_determineLabelsByAlphaExpansion、DfD::_calcTotalCost\n"
              << "概要: 固定期待ラベル、初期・最終コスト・返却currentCost、型・shape・範囲・入力保持を確認\n"
              << "入力 dataCost (K,H,W): (" << dataCost.dimension(0) << ','
              << dataCost.dimension(1) << ',' << dataCost.dimension(2) << ")\n";
    for (Eigen::Index k = 0; k < dataCost.dimension(0); ++k) {
        Eigen::Tensor<double, 2> matrix = dataCost.chip(k, 0);
        std::cout << "K=" << k << '\n' << matrix << '\n';
    }
    std::cout << "入力 smoothnessWeight: " << weight
              << "\n実行したコード: auto [labels, currentCost] = DfD::_determineLabelsByAlphaExpansion(dataCost, weight); "
                 "std::get<0>(DfD::_calcTotalCost(dataCost, labels, weight));\n"
              << "期待条件: MatrixXi、shape(H,W)、ラベルが[0,K)、整数行列は完全一致、"
                 "コストは絶対誤差1e-4以下、初期コスト以下、入力保持\n"
              << "期待出力 labelMap:\n" << expected
              << "\n期待出力 初期コスト: " << expectedInitial << "、最終コスト: " << expectedFinal
              << "、currentCost: " << expectedFinal << '\n';

    // 対象を直接実行する。出力を書き換えず、実際の総コスト関数で評価する。
    const Eigen::Tensor<double, 3> original = dataCost;
    auto result = DfD::_determineLabelsByAlphaExpansion(dataCost, weight);
    static_assert(std::is_same_v<decltype(result), std::pair<Eigen::MatrixXi, double>>);
    const auto& labels = result.first;
    const double currentCost = result.second;
    static_assert(std::is_same_v<std::decay_t<decltype(labels)>, Eigen::MatrixXi>);
    const Eigen::MatrixXi initialLabels = Eigen::MatrixXi::Zero(dataCost.dimension(1), dataCost.dimension(2));
    const double initialCost = std::get<0>(DfD::_calcTotalCost(dataCost, initialLabels, weight));

    // shape・ラベル範囲を確認してから、出力ラベルを使って最終コストを計算する。
    bool passed = labels.rows() == expected.rows() && labels.cols() == expected.cols() &&
                  labels.rows() == dataCost.dimension(1) && labels.cols() == dataCost.dimension(2);
    const bool validLabels = labels.size() > 0 &&
        (labels.array() >= 0).all() && (labels.array() < dataCost.dimension(0)).all();
    std::cout << "実際の出力 labelMap:\n" << labels << '\n';
    if (passed && validLabels) {
        const double finalCost = std::get<0>(DfD::_calcTotalCost(dataCost, labels, weight));
        const double initialError = std::abs(initialCost - expectedInitial);
        const double finalError = std::abs(finalCost - expectedFinal);
        passed = (labels.array() == expected.array()).all() &&
                 std::isfinite(initialCost) && std::isfinite(finalCost) &&
                 initialError <= tolerance && finalError <= tolerance &&
                 finalCost <= initialCost + tolerance &&
                 std::isfinite(currentCost) &&
                 std::abs(currentCost - expectedFinal) <= tolerance &&
                 std::abs(currentCost - finalCost) <= tolerance;
        std::cout << "実際の初期コスト: " << initialCost << "、最終コスト: " << finalCost
                  << "、currentCost: " << currentCost
                  << "\n絶対誤差（初期、最終）: (" << initialError << ", " << finalError
                  << ")\n許容誤差: " << tolerance << '\n';
    } else {
        passed = false;
        std::cout << "shapeまたはラベル範囲が不一致のため最終コスト計算を省略\n";
    }

    // 不変条件: コスト配列のshape・値をそのまま保持する。
    bool unchanged = dataCost.dimensions() == original.dimensions();
    if (unchanged) {
        for (Eigen::Index i = 0; i < dataCost.size(); ++i) {
            if (dataCost.data()[i] != original.data()[i]) unchanged = false;
        }
    }
    passed = passed && unchanged;
    std::cout << "入力保持: " << (unchanged ? "合格" : "不合格")
              << "\n期待出力との比較: " << (passed ? "一致" : "不一致")
              << "\n[" << category << ' ' << number << "] " << (passed ? "合格" : "不合格") << '\n';
    return passed;
}
}  // namespace

int main() {
    std::cout << std::setprecision(17);
    int individualPassed = 0, integrationPassed = 0;
    auto finish = [&]() {
        std::cout << "\n個別テスト: " << individualPassed << "/9件合格\n"
                  << "統合テスト: " << integrationPassed << "/1件合格\n"
                  << "異常系テスト: 0/0件合格（入力チェック省略の指定）\n"
                  << "全体: " << individualPassed + integrationPassed << "/10件合格\n";
        if (individualPassed + integrationPassed < 10) std::cout << "最初の不合格で停止。後続ケースは未実行。\n";
        return individualPassed == 9 && integrationPassed == 1 ? 0 : 1;
    };
    Eigen::MatrixXi zeros = Eigen::MatrixXi::Zero(1, 2);
    Eigen::MatrixXi ones = Eigen::MatrixXi::Ones(1, 2);

    // [個別テスト 1] DfD::_determineLabelsByAlphaExpansion: K=1では初期ラベル0のまま。
    Eigen::Tensor<double, 3> singleLabel(1, 1, 2); singleLabel.setValues({{{3,1}}});
    if (!runCase("個別テスト", 1, "K=1", singleLabel, 0.04, zeros, 4, 4)) return finish();
    ++individualPassed;

    // [個別テスト 2] DfD::_determineLabelsByAlphaExpansion: 同値の画素を維持し、改善画素だけ採用。
    Eigen::Tensor<double, 3> equalPixel(2, 1, 2); equalPixel.setValues({{{1,1}},{{1,0}}});
    Eigen::MatrixXi mixed(1, 2); mixed << 0,1;
    if (!runCase("個別テスト", 2, "画素コスト同値と改善", equalPixel, 0, mixed, 2, 1)) return finish();
    ++individualPassed;

    // [個別テスト 3] DfD::_determineLabelsByAlphaExpansion: 総コストが増加する仮置きを拒否。
    Eigen::Tensor<double, 3> partial(2, 1, 2); partial.setValues({{{1,1}},{{0,2}}});
    if (!runCase("個別テスト", 3, "総コスト増加で拒否", partial, 2, zeros, 2, 2)) return finish();
    ++individualPassed;

    // [個別テスト 4] DfD::_determineLabelsByAlphaExpansion: 総コスト同値でも変更を拒否。
    if (!runCase("個別テスト", 4, "総コスト同値で維持", partial, 1, zeros, 2, 2)) return finish();
    ++individualPassed;

    // [個別テスト 5] DfD::_determineLabelsByAlphaExpansion: 拒否後もラベル2を評価する。
    Eigen::Tensor<double, 3> later(3, 1, 2); later.setValues({{{1,1}},{{0,2}},{{0,0}}});
    Eigen::MatrixXi twos = Eigen::MatrixXi::Constant(1, 2, 2);
    if (!runCase("個別テスト", 5, "拒否後も次の候補を処理", later, 2, twos, 2, 0)) return finish();
    ++individualPassed;

    // [個別テスト 6] DfD::_determineLabelsByAlphaExpansion: 現在の採用済みラベルとの比較。
    Eigen::Tensor<double, 3> sequential(3, 1, 2); sequential.setValues({{{10,10}},{{1,5}},{{3,0}}});
    Eigen::MatrixXi sequentialExpected(1, 2); sequentialExpected << 1,2;
    if (!runCase("個別テスト", 6, "採用済みラベルとの比較", sequential, 0, sequentialExpected, 20, 1)) return finish();
    ++individualPassed;

    // [個別テスト 7] DfD::_determineLabelsByAlphaExpansion: currentCost更新後の増加を拒否。
    Eigen::Tensor<double, 3> updatedCost(3, 1, 2); updatedCost.setValues({{{10,10}},{{0,0}},{{-1,1}}});
    if (!runCase("個別テスト", 7, "採用後のcurrentCost更新", updatedCost, 2, ones, 20, 0)) return finish();
    ++individualPassed;

    // [個別テスト 8] DfD::_determineLabelsByAlphaExpansion: 負の有限データコストを許容。
    Eigen::Tensor<double, 3> negative(2, 1, 2); negative.setValues({{{-1,-1}},{{-2,-3}}});
    if (!runCase("個別テスト", 8, "負のデータコスト", negative, 0.04, ones, -2, -5)) return finish();
    ++individualPassed;

    // [個別テスト 9] DfD::_determineLabelsByAlphaExpansion: 1画素の境界処理。
    Eigen::Tensor<double, 3> singlePixel(2, 1, 1); singlePixel.setValues({{{2}},{{1}}});
    Eigen::MatrixXi one = Eigen::MatrixXi::Ones(1, 1);
    if (!runCase("個別テスト", 9, "1画素画像", singlePixel, 10, one, 2, 1)) return finish();
    ++individualPassed;

    // [統合テスト 1] DfD::_determineLabelsByAlphaExpansion・DfD::_calcTotalCost: 仕様書の10→6.08。
    Eigen::Tensor<double, 3> commonCost(2, 2, 2); commonCost.setValues({{{1,2},{3,4}},{{4,3},{2,1}}});
    Eigen::MatrixXi commonExpected(2, 2); commonExpected << 0,0,1,1;
    if (runCase("統合テスト", 1, "2×2既知コストの採用", commonCost, 0.04, commonExpected, 10, 6.08)) ++integrationPassed;
    return finish();
}
