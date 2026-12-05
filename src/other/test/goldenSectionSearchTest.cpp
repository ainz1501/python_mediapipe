#include "depthFromDefocus.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <type_traits>
#include <string>

namespace {
// 入力を実関数へ直接渡し、固定期待MSE・全入力の保持を確認する共通処理。
bool runCase(const char* category,int number,const char* name,double near,double far, const Eigen::Tensor<double,3>& image,const DfD::FocalStack& stack, Eigen::Index y,Eigen::Index x,int maxIterations,double tolerance,double expected,bool omit=false) {
    std::cout << '\n' << '[' << category << ' ' << number << "] " << name
              << "\n対象関数: DfD::_goldenSectionSearch\n概要: 実MSEによる区間更新・停止と返却深度を固定期待値と比較\n"
              << "入力 optNear: " << near << "、optFar: " << far << "、maxIteretionLim: " << maxIterations << "、comvergenceTolerance: " << tolerance << (omit ? "（反復条件省略）" : "（明示指定）") << "\n入力 AIFImage(C,H,W): (" << image.dimension(0) << ','
              << image.dimension(1) << ',' << image.dimension(2) << ")\n";
    for (Eigen::Index c=0;c<image.dimension(0);++c) {
        Eigen::Tensor<double,2> matrix=image.chip(c,0);std::cout << "C=" << c << '\n' << matrix << '\n';
    }
    std::cout << "入力 focalStack.img(K,C,H,W): (" << stack.img.dimension(0) << ',' << stack.img.dimension(1)
              << ',' << stack.img.dimension(2) << ',' << stack.img.dimension(3) << ")\n";
    for (Eigen::Index k=0;k<stack.img.dimension(0);++k) {
        Eigen::Tensor<double,3> item=stack.img.chip(k,0);
        for (Eigen::Index c=0;c<item.dimension(0);++c) {
            Eigen::Tensor<double,2> matrix=item.chip(c,0);std::cout << "K=" << k << ",C=" << c << '\n' << matrix << '\n';
        }
    }
    std::cout << "入力 focalLength: " << stack.focalLength << "\n入力 focusDistance:\n" << stack.focusDistance
              << "\n入力 apertureDiameter: " << stack.apertureDiameter << "\n入力 pixelSize: " << stack.pixelSize
              << "\n入力 imageHeight: " << stack.imageHeight << "、imageWidth: " << stack.imageWidth
              << "\n入力 allImg:\n" << stack.allImg << "\n入力 y=" << y << "、x=" << x
              << "\n呼び出し先の現在の設定: maxKernelSize=" << DfD::DfDDefaults::maxKernelSize
              << "、minBlurRadius=" << DfD::DfDDefaults::minBlurRadius
              << "\n実行したコード: " << (omit ? "DfD::_goldenSectionSearch(near,far,image,stack,y,x);\n" : "DfD::_goldenSectionSearch(near,far,image,stack,y,x,maxIterations,tolerance);\n")
              << "期待条件: double、有限・入力区間内、rtol=0・atol=1e-4、全入力保持\n期待出力 depth: " << expected << '\n';
    // 実関数・実補助関数を使用し、入出力や実装を差し替えない。
    const Eigen::Tensor<double,3> originalImage=image;
    const DfD::FocalStack original=stack;
    const auto result=omit ? DfD::_goldenSectionSearch(near,far,image,stack,y,x) : DfD::_goldenSectionSearch(near,far,image,stack,y,x,maxIterations,tolerance);
    // 第9戻り値は完了した反復回数。MSE閾値停止と反復上限停止を固定期待値で比較する。
    static_assert(std::tuple_size_v<decltype(result)> == 9);
    const int expectedIterations = std::string(category)=="統合テスト" ? (number==2 ? 100 : 1) : ((number==6 || number==8 || number==10) ? 3 : 1);
    const auto iterationCount = std::get<8>(result);
    static_assert(std::is_same_v<std::remove_cv_t<decltype(iterationCount)>,int>);
    std::cout << "期待出力 iterationCount: " << expectedIterations << "\n実際の出力 iterationCount: " << iterationCount << '\n';
    const auto actual = std::get<0>(result);
    const auto phi = std::get<1>(result);
    static_assert(std::is_same_v<std::remove_cv_t<decltype(actual)>,double>);
    static_assert(std::is_same_v<std::remove_cv_t<decltype(phi)>,double>);
    // 黄金比の追加出力を固定期待値と比較する。
    const bool phiMatches=std::isfinite(phi) && std::abs(phi-1.618033988749895)<=1e-4;
    std::cout << "期待出力 phi: 1.618033988749895\n実際の出力 phi: " << phi << '\n';
    // shape・画像値・光学値・派生プロパティが全て保持されることを確認する。
    bool unchanged=image.dimensions()==originalImage.dimensions() && stack.img.dimensions()==original.img.dimensions() &&
        stack.allImg.rows()==original.allImg.rows() && stack.allImg.cols()==original.allImg.cols() &&
        (stack.allImg.array()==original.allImg.array()).all() && stack.focusDistance.size()==original.focusDistance.size() &&
        (stack.focusDistance.array()==original.focusDistance.array()).all() && stack.focalLength==original.focalLength &&
        stack.apertureDiameter==original.apertureDiameter && stack.pixelSize==original.pixelSize &&
        stack.imageHeight==original.imageHeight && stack.imageWidth==original.imageWidth;
    if (image.dimensions()==originalImage.dimensions()) {
        for (Eigen::Index i=0;i<image.size();++i) if (image.data()[i]!=originalImage.data()[i]) unchanged=false;
    }
    if (stack.img.dimensions()==original.img.dimensions()) {
        for (Eigen::Index i=0;i<stack.img.size();++i) if (stack.img.data()[i]!=original.img.data()[i]) unchanged=false;
    }
    bool passed=std::isfinite(actual) && actual>=near && actual<=far && std::abs(actual-expected)<=1e-4 && unchanged && phiMatches && iterationCount==expectedIterations;
    // 非自明なGaussianのケースでは、返却点でもMSE閾値に未達であることを確認する。
    if (std::string(category)=="個別テスト" && number>=7 && number<=9) {
        const double error=DfD::_calcDepthMSE(actual,image,stack,y,x);
        passed=passed && std::isfinite(error) && error>tolerance;
        std::cout << "反復上限停止の条件確認: 返却点MSE=" << error << "、MSE閾値=" << tolerance << '\n';
    }
    std::cout << "実際の出力 depth: " << actual << "\n絶対誤差: " << std::abs(actual-expected)
              << "\n入力保持: " << (unchanged?"合格":"不合格") << "\n期待出力との比較: " << (passed?"一致":"不一致")
              << "\n[" << category << ' ' << number << "] " << (passed?"合格":"不合格") << '\n';
    return passed;
}
}

int main() {
    std::cout << std::setprecision(17);
    int individual=0,integration=0;
    auto finish=[&]() {
        std::cout << "\n個別テスト: " << individual << "/10件合格\n統合テスト: " << integration << "/2件合格\n"
                  << "異常系テスト: 0/0件（入力チェック省略）\n全体: " << individual+integration << "/12件合格\n";
        if (individual+integration<12) std::cout << "最初の不合格で停止。後続ケースは未実行。\n";
        return individual==10 && integration==2 ? 0:1;
    };
    Eigen::Tensor<double,4> images(2,2,2,2);
    images.setValues({{{{1,2},{3,4}},{{5,6},{7,8}}},{{{1,2},{3,4}},{{5,6},{7,8}}}});
    Eigen::Tensor<double,3> image=images.chip(0,0);
    Eigen::VectorXd focus(2);focus<<1,2;
    DfD::FocalStack tied(images,0.05,focus,0.01,1.0);
    // [個別テスト 1] DfD::_goldenSectionSearch: 省略した反復条件、実MSE0、同点時のZ3返却。
    if (!runCase("個別テスト",1,"既定条件・同点",1,2,image,tied,0,1,100,0.01,1.381966011250105,true)) return finish();
    ++individual;
    // [個別テスト 2] DfD::_goldenSectionSearch: 同じ既定条件を明示指定する。
    if (!runCase("個別テスト",2,"既定条件の明示",1,2,image,tied,0,1,100,0.01,1.381966011250105)) return finish();
    ++individual;
    // [個別テスト 3] DfD::_goldenSectionSearch: 異なる区間と座標で左側評価点を返す。
    if (!runCase("個別テスト",3,"狭い区間",4.9,5.1,image,tied,1,0,100,0.01,4.976393202250021)) return finish();
    ++individual;
    // [個別テスト 4] DfD::_goldenSectionSearch: 上限1・閾値0の正常境界。MSE=0でも停止。
    if (!runCase("個別テスト",4,"上限1と閾値0",1,2,image,tied,0,1,1,0,1.381966011250105)) return finish();
    ++individual;
    Eigen::Tensor<double,3> shifted=image;
    for (Eigen::Index i=0;i<shifted.size();++i) shifted.data()[i]+=1;
    // [個別テスト 5] DfD::_goldenSectionSearch: MSE=1は閾値1と等しく、初回で停止する。
    if (!runCase("個別テスト",5,"MSE閾値との等値",1,2,shifted,tied,0,1,100,1,1.381966011250105)) return finish();
    ++individual;
    // [個別テスト 6] DfD::_goldenSectionSearch: 正の同点MSEで左区間を3回更新する。
    if (!runCase("個別テスト",6,"同点・3回反復",1,2,shifted,tied,0,1,3,0,1.1458980337503155)) return finish();
    ++individual;
    Eigen::Tensor<double,4> single(1,1,1,1);single.setZero();
    Eigen::Tensor<double,3> source(1,1,1);source.setConstant(9);
    Eigen::VectorXd oneFocus(1);oneFocus<<2;
    DfD::FocalStack gaussian(single,1,oneFocus,8,0.25);
    // [個別テスト 7] DfD::_goldenSectionSearch: 非自明な実MSEで右側Z4を選び、上限1で停止。
    if (!runCase("個別テスト",7,"右更新・上限1",3,4,source,gaussian,0,0,1,0,3.618033988749895)) return finish();
    ++individual;
    // [個別テスト 8] DfD::_goldenSectionSearch: 3回の右更新後、最後のZ4を返す。
    if (!runCase("個別テスト",8,"右更新・上限3",3,4,source,gaussian,0,0,3,0,3.8541019662496847)) return finish();
    ++individual;
    // [個別テスト 9] DfD::_goldenSectionSearch: 非自明な実MSEで左側Z3を返す。
    if (!runCase("個別テスト",9,"左更新・上限1",1.1,1.4,source,gaussian,0,0,1,0,1.2145898033750315)) return finish();
    ++individual;
    // [個別テスト 10] DfD::_goldenSectionSearch: 別ファイルから反復条件を変更し、省略時へ反映する。
    const int savedLimit=DfD::DfDDefaults::goldenSectionMaxIteration;
    const double savedTolerance=DfD::DfDDefaults::goldenSectionTolerance;
    DfD::DfDDefaults::goldenSectionMaxIteration=3;DfD::DfDDefaults::goldenSectionTolerance=0;
    const bool runtimePassed=runCase("個別テスト",10,"実行中の既定値変更",1,2,shifted,tied,0,1,3,0,1.1458980337503155,true);
    DfD::DfDDefaults::goldenSectionMaxIteration=savedLimit;DfD::DfDDefaults::goldenSectionTolerance=savedTolerance;
    if (!runtimePassed) return finish();
    ++individual;
    // [統合テスト 1] DfD::_gridSearch・DfD::_goldenSectionSearch: 同点区間を引き継ぎ、実MSE0で初回終了。
    const auto grid=DfD::_gridSearch(image,tied,0,1);
    const double low=std::get<0>(grid),high=std::get<1>(grid);
    std::cout << "\n統合準備: 実行コード DfD::_gridSearch(image,tied,0,1);\n期待区間: (0.1,0.2)\n実際の区間: (" << low << ',' << high << ")\n";
    if (std::abs(low-0.1)>1e-4 || std::abs(high-0.2)>1e-4) return finish();
    if (!runCase("統合テスト",1,"グリッド区間・MSE0",low,high,image,tied,0,1,100,0.01,0.13819660112501053,true)) return finish();
    ++integration;
    // [統合テスト 2] DfD::_gridSearch・DfD::_goldenSectionSearch: 正の同点MSE32、100反復の上限停止。
    images.setValues({{{{1,2},{3,4}},{{5,6},{7,8}}},{{{9,10},{11,12}},{{13,14},{15,16}}}});
    DfD::FocalStack positive(images,0.05,focus,0.01,1.0);
    const auto positiveGrid=DfD::_gridSearch(image,positive,0,1);
    if (!runCase("統合テスト",2,"グリッド区間・正の同点MSE",std::get<0>(positiveGrid),std::get<1>(positiveGrid),
                 image,positive,0,1,100,0.01,0.1,true)) return finish();
    ++integration;
    return finish();
}
