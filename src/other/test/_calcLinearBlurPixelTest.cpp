#include "depthFromDefocus.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
// 入力と期待値だけを準備し、各座標を実関数へ直接渡して比較する。
bool runCase(int number, const char* name, const Eigen::VectorXd& input, const Eigen::MatrixXd& kernel, Eigen::Index H, Eigen::Index W, const std::vector<std::pair<Eigen::Index,Eigen::Index>>& coordinates, const Eigen::VectorXd& expected) {
    std::cout << "\n[個別テスト " << number << "] " << name
              << "\n対象関数: DfD::_calcLinearBlurPixel\n概要: " << name
              << "\n入力 inputVector:\n" << input << "\n入力 blurKernel:\n" << kernel << "\n入力 H=" << H << ", W=" << W
              << "\n入力 座標(x,y): ";
    for (const auto& coordinate : coordinates) std::cout << '(' << coordinate.first << ',' << coordinate.second << ") ";
    std::cout << "\n実行したコード: DfD::_calcLinearBlurPixel(input,kernel,H,W,x,y);"
              << "\n期待条件: double、有限、rtol=0・atol=1e-4、入力ベクトル・カーネル保持\n期待出力:\n" << expected << '\n';
    const Eigen::VectorXd originalInput=input;
    const Eigen::MatrixXd originalKernel=kernel;
    Eigen::VectorXd actual(coordinates.size());
    // 実装の置換や返却値の加工はせず、doubleをそのまま表示・比較する。
    for (std::size_t i=0;i<coordinates.size();++i) {
        const auto value=DfD::_calcLinearBlurPixel(input,kernel,H,W,coordinates[i].first,coordinates[i].second);
        static_assert(std::is_same_v<std::remove_cv_t<decltype(value)>,double>);
        actual(static_cast<Eigen::Index>(i))=value;
    }
    const bool unchanged=input.size()==originalInput.size() && (input.array()==originalInput.array()).all()
        && kernel.rows()==originalKernel.rows() && kernel.cols()==originalKernel.cols() && (kernel.array()==originalKernel.array()).all();
    const bool passed=actual.size()==expected.size() && actual.allFinite() && (actual-expected).cwiseAbs().maxCoeff()<=1e-4 && unchanged;
    std::cout << "実際の出力:\n" << actual << "\n入力保持: " << (unchanged?"一致":"不一致")
              << "\n期待出力との比較: " << (passed?"一致":"不一致")
              << "\n[個別テスト " << number << "] " << (passed?"合格":"不合格") << '\n';
    return passed;
}
}

int main() {
    std::cout << std::setprecision(17);
    int passed=0;
    auto finish=[&]() {
        std::cout << "\n個別テスト: " << passed << "/5件合格\n統合テスト: 0/0件（applyAの実装後に専用テストで検証）"
                  << "\n異常系テスト: 0/0件（仕様により入力チェック省略）\n全体: " << passed << "/5件合格\n";
        if (passed<5) std::cout << "最初の不合格で停止。後続ケースは未実行。\n";
        return passed==5?0:1;
    };
    // [個別テスト 1] 符号付き2×2画像の全座標で、既知のGaussian重み付き積和を比較する。
    Eigen::VectorXd input(4);input << -1,2,-3,4;
    Eigen::MatrixXd kernel(3,3);kernel << 1,2,1,2,4,2,1,2,1;kernel/=16.0;
    Eigen::VectorXd expected(4);expected << -0.125,0.6875,-0.25,0.8125;
    if (!runCase(1,"符号付き2×2画像の全画素",input,kernel,2,2,{{0,0},{1,0},{0,1},{1,1}},expected)) return finish();
    ++passed;
    // [個別テスト 2] 単位カーネルで255超過と負値をそのまま返すことを確認する。
    Eigen::MatrixXd identity=Eigen::MatrixXd::Ones(1,1);
    Eigen::VectorXd single(1),oneExpected(1);single << 300;oneExpected << 300;
    if (!runCase(2,"クリッピングなし・255超過",single,identity,1,1,{{0,0}},oneExpected)) return finish();
    single << -5;oneExpected << -5;
    if (!runCase(2,"クリッピングなし・負値",single,identity,1,1,{{0,0}},oneExpected)) return finish();
    ++passed;
    // [個別テスト 3] 画像外を0とし、境界で重みを再正規化しないことを既知値1で確認する。
    single << 9;oneExpected << 1;
    const Eigen::MatrixXd uniform=Eigen::MatrixXd::Constant(3,3,1.0/9.0);
    if (!runCase(3,"画像外0と境界再正規化なし",single,uniform,1,1,{{0,0}},oneExpected)) return finish();
    ++passed;
    // [個別テスト 4] 右隣だけを参照する非対称カーネルで、非反転と範囲外の扱いを確認する。
    Eigen::MatrixXd right=Eigen::MatrixXd::Zero(3,3);right(1,2)=1;
    Eigen::VectorXd twoExpected(2);twoExpected << 2,0;
    if (!runCase(4,"カーネル非反転と右端の画像外0",input,right,2,2,{{0,0},{1,0}},twoExpected)) return finish();
    ++passed;
    // [個別テスト 5] 同じ行優先ベクトルで横長・縦長の座標復元をそれぞれ確認する。
    Eigen::VectorXd line(3);line << 11,22,33;oneExpected << 33;
    if (!runCase(5,"横長1×3の座標対応",line,identity,1,3,{{2,0}},oneExpected)) return finish();
    if (!runCase(5,"縦長3×1の座標対応",line,identity,3,1,{{0,2}},oneExpected)) return finish();
    ++passed;
    return finish();
}
