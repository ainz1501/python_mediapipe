#include "depthFromDefocus.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <type_traits>

namespace {
// 実関数へ直接入力し、固定期待値・shape・範囲・全入力の保持を比較する。
bool runCase(const char* category,int number,const char* name,
             const Eigen::Tensor<double,3>& image,const DfD::FocalStack& stack,
             const Eigen::MatrixXd& expected, double expectedMSE) {
    std::cout << '\n' << '[' << category << ' ' << number << "] " << name
              << "\n対象関数: DfD::_optimizeDepthMap\n概要: 実探索による全画素の深度マップを固定期待値と比較\n入力 AIFImage(C,H,W): ("
              << image.dimension(0) << ',' << image.dimension(1) << ',' << image.dimension(2) << ")\n";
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
    using namespace DfD::DfDDefaults;
    std::cout << "入力 focalLength: " << stack.focalLength << "\n入力 focusDistance:\n" << stack.focusDistance
              << "\n入力 apertureDiameter: " << stack.apertureDiameter << "\n入力 pixelSize: " << stack.pixelSize
              << "\n入力 imageHeight: " << stack.imageHeight << "、imageWidth: " << stack.imageWidth
              << "\n入力 allImg:\n" << stack.allImg
              << "\n設定 maxKernelSize=" << maxKernelSize << ", minBlurRadius=" << minBlurRadius
              << ", nearDepth=" << nearDepth << ", farDepth=" << farDepth << ", depthSamplingNum=" << depthSamplingNum
              << ", goldenSectionMaxIteration=" << goldenSectionMaxIteration << ", goldenSectionTolerance=" << goldenSectionTolerance
              << "\n実行したコード: DfD::_optimizeDepthMap(image,stack);\n"
              << "期待条件: tuple(MatrixXd(H,W),double,double,double)、探索区間とMSEの固定期待値、MSEは有限・[0,65025]、深度は有限・探索範囲内、rtol=0・atol=1e-4、全入力保持\n期待出力 depthMap:\n" << expected << '\n';
    const Eigen::Tensor<double,3> originalImage=image;
    const DfD::FocalStack original=stack;
    const auto result=DfD::_optimizeDepthMap(image,stack);
    static_assert(std::is_same_v<std::remove_cv_t<decltype(result)>,std::tuple<Eigen::MatrixXd,double,double,double>>);
    const auto& actual=std::get<0>(result);
    const double optNear=std::get<1>(result),optFar=std::get<2>(result);
    // 第4戻り値は最後の画素のMSE。固定期待値と比較する。
    const double mse=std::get<3>(result);
    const bool validMSE=std::isfinite(mse) && mse>=0 && mse<=65025 && std::abs(mse-expectedMSE)<=1e-4;
    std::cout << "期待出力 MSE: " << expectedMSE << "\n実際の出力 MSE: " << mse << '\n';
    // 全候補が同点の既知入力では、最後の画素も先頭と次候補が探索区間となる。
    const double expectedNear=nearDepth;
    const double expectedFar=nearDepth+(farDepth-nearDepth)/(depthSamplingNum-1);
    const bool interval=std::isfinite(optNear) && std::isfinite(optFar) && optNear<optFar
        && std::abs(optNear-expectedNear)<=1e-4 && std::abs(optFar-expectedFar)<=1e-4;
    std::cout << "期待出力 optNear: " << expectedNear << "、optFar: " << expectedFar
              << "\n実際の出力 optNear: " << optNear << "、optFar: " << optFar << '\n';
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
    const bool shape=actual.rows()==stack.img.dimension(2) && actual.cols()==stack.img.dimension(3)
        && actual.rows()==expected.rows() && actual.cols()==expected.cols();
    const bool passed=validMSE && interval && shape && actual.allFinite() && (actual.array()>=nearDepth).all()
        && (actual.array()<=farDepth).all() && (actual-expected).cwiseAbs().maxCoeff()<=1e-4 && unchanged;
    std::cout << "実際の出力 depthMap:\n" << actual << "\n入力保持: " << (unchanged?"合格":"不合格")
              << "\n期待出力との比較: " << (passed?"一致":"不一致")
              << "\n[" << category << ' ' << number << "] " << (passed?"合格":"不合格") << '\n';
    return passed;
}
}
int main() {
    std::cout << std::setprecision(17);
    int individual=0,integration=0;
    auto finish=[&]() {
        std::cout << "\n個別テスト: " << individual << "/4件合格\n統合テスト: " << integration
                  << "/2件合格\n異常系テスト: 0/0件（入力チェック省略）\n全体: " << individual+integration << "/6件合格\n";
        if (individual+integration<6) std::cout << "最初の不合格で停止。後続ケースは未実行。\n";
        return individual==4 && integration==2?0:1;
    };
    Eigen::VectorXd focus(2);focus<<1,2;
    Eigen::VectorXd oneFocus(1);oneFocus<<1;
    // [個別テスト 1] DfD::_optimizeDepthMap: 正の同点MSEで反復上限まで探索する。
    Eigen::Tensor<double,4> opposite(2,1,1,2);opposite.setValues({{{{0,255}}},{{{255,0}}}});
    Eigen::Tensor<double,3> image=opposite.chip(0,0);
    DfD::FocalStack stack(opposite,0.05,focus,0.01,1);
    if (!runCase("個別テスト",1,"正の同点MSE",image,stack,Eigen::MatrixXd::Constant(1,2,0.1),32512.5)) return finish();
    ++individual;
    // [個別テスト 2] DfD::_optimizeDepthMap: 複数チャネルの同一画像でMSE0の初回深度を比較する。
    Eigen::Tensor<double,4> multi(1,2,2,2);multi.setValues({{{{1,2},{3,4}},{{5,6},{7,8}}}});
    Eigen::Tensor<double,3> multiImage=multi.chip(0,0);
    DfD::FocalStack multiStack(multi,0.05,oneFocus,0.01,1);
    if (!runCase("個別テスト",2,"2チャネルの同一画像",multiImage,multiStack,Eigen::MatrixXd::Constant(2,2,0.13819660112501053),0.0)) return finish();
    ++individual;
    // [個別テスト 3] DfD::_optimizeDepthMap: 非正方形の全画素が出力されることを確認する。
    Eigen::Tensor<double,4> zeros(1,1,3,2);zeros.setZero();
    Eigen::Tensor<double,3> zeroImage=zeros.chip(0,0);
    DfD::FocalStack zeroStack(zeros,0.05,oneFocus,0.01,1);
    if (!runCase("個別テスト",3,"3行2列のゼロ画像",zeroImage,zeroStack,Eigen::MatrixXd::Constant(3,2,0.13819660112501053),0.0)) return finish();
    ++individual;
    // [個別テスト 4] DfD::_optimizeDepthMap: 最小1画素でも行列として返す。
    Eigen::Tensor<double,4> single(1,1,1,1);single.setConstant(9);
    Eigen::Tensor<double,3> singleImage=single.chip(0,0);
    DfD::FocalStack singleStack(single,0.05,oneFocus,0.01,1);
    if (!runCase("個別テスト",4,"1画素",singleImage,singleStack,Eigen::MatrixXd::Constant(1,1,0.13819660112501053),0.0)) return finish();
    ++individual;
    // [統合テスト 1] DfD::_optimizeDepthMap: 画素ごとに異なるMSEによる停止と格納位置を確認する。
    Eigen::Tensor<double,4> pattern(1,1,2,3);pattern.setValues({{{{0,1,0},{1,0,1}}}});
    Eigen::Tensor<double,3> patternImage(1,2,3);patternImage.setZero();
    DfD::FocalStack patternStack(pattern,0.05,oneFocus,0.01,1);
    Eigen::MatrixXd expected(2,3);expected<<0.13819660112501053,0.1,0.13819660112501053,0.1,0.13819660112501053,0.1;
    if (!runCase("統合テスト",1,"各画素の実探索と格納",patternImage,patternStack,expected,1.0)) return finish();
    ++integration;
    // [統合テスト 2] DfD::_optimizeDepthMap: 公開探索設定を変更して実補助関数への受け渡しを確認する。
    using namespace DfD::DfDDefaults;
    const int savedSize=maxKernelSize,savedSamples=depthSamplingNum,savedIterations=goldenSectionMaxIteration;
    const double savedNear=nearDepth,savedFar=farDepth,savedTolerance=goldenSectionTolerance;
    maxKernelSize=1;nearDepth=1;farDepth=3;depthSamplingNum=3;goldenSectionMaxIteration=3;goldenSectionTolerance=0;
    expected<<1.381966011250105,1.1458980337503155,1.381966011250105,1.1458980337503155,1.381966011250105,1.1458980337503155;
    const bool passed=runCase("統合テスト",2,"探索条件の反映",patternImage,patternStack,expected,1.0);
    // 他のテストへ影響しないよう、通常の公開設定を復元する。
    maxKernelSize=savedSize;nearDepth=savedNear;farDepth=savedFar;depthSamplingNum=savedSamples;
    goldenSectionMaxIteration=savedIterations;goldenSectionTolerance=savedTolerance;
    if (passed) ++integration;
    return finish();
}
