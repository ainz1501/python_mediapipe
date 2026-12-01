#include "depthFromDefocus.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <type_traits>

namespace {
// 入力を実関数へ直接渡し、固定期待MSE・全入力の保持を確認する共通処理。
bool runCase(const char* category,int number,const char* name,double depth,
             const Eigen::Tensor<double,3>& image,const DfD::FocalStack& stack,
             Eigen::Index y,Eigen::Index x,double expected) {
    std::cout << '\n' << '[' << category << ' ' << number << "] " << name
              << "\n対象関数: DfD::_calcDepthMSE\n概要: 単一深度の実カーネル・画素積和・MSEを固定期待値と比較\n"
              << "入力 depth: " << depth << "\n入力 AIFImage(C,H,W): (" << image.dimension(0) << ','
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
              << "\n実行したコード: DfD::_calcDepthMSE(depth,image,stack,y,x);\n"
              << "期待条件: double、有限・[0,65025]、rtol=0・atol=1e-4、全入力保持\n期待出力 MSE: " << expected << '\n';
    // 実関数・実補助関数を使用し、入出力や実装を差し替えない。
    const Eigen::Tensor<double,3> originalImage=image;
    const DfD::FocalStack original=stack;
    const auto actual=DfD::_calcDepthMSE(depth,image,stack,y,x);
    static_assert(std::is_same_v<std::remove_cv_t<decltype(actual)>,double>);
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
    const bool passed=std::isfinite(actual) && actual>=0 && actual<=65025 && std::abs(actual-expected)<=1e-4 && unchanged;
    std::cout << "実際の出力 MSE: " << actual << "\n絶対誤差: " << std::abs(actual-expected)
              << "\n入力保持: " << (unchanged?"合格":"不合格") << "\n期待出力との比較: " << (passed?"一致":"不一致")
              << "\n[" << category << ' ' << number << "] " << (passed?"合格":"不合格") << '\n';
    return passed;
}
}

int main() {
    std::cout << std::setprecision(17);
    int individual=0,integration=0;
    auto finish=[&]() {
        std::cout << "\n個別テスト: " << individual << "/7件合格\n統合テスト: " << integration << "/3件合格\n"
                  << "異常系テスト: 0/0件（入力チェック省略）\n全体: " << individual+integration << "/10件合格\n";
        if (individual+integration<10) std::cout << "最初の不合格で停止。後続ケースは未実行。\n";
        return individual==7 && integration==3 ? 0:1;
    };
    Eigen::Tensor<double,4> images(2,2,2,2);
    images.setValues({{{{1,2},{3,4}},{{5,6},{7,8}}},{{{9,10},{11,12}},{{13,14},{15,16}}}});
    Eigen::Tensor<double,3> image=images.chip(0,0);
    Eigen::VectorXd focus(2);focus<<1,2;
    DfD::FocalStack stack(images,0.05,focus,0.01,1.0);
    // [個別テスト 1] DfD::_calcDepthMSE: 2画像・2チャネルの同じ座標を比較する。
    if (!runCase("個別テスト",1,"共通入力の実MSE",1.5,image,stack,0,1,32)) return finish();
    ++individual;
    // [個別テスト 2] DfD::_calcDepthMSE: 通常の入力準備としてAIF全要素を1増やす。
    Eigen::Tensor<double,3> shifted=image;
    for (Eigen::Index i=0;i<shifted.size();++i) shifted.data()[i]+=1;
    if (!runCase("個別テスト",2,"AIF+1の既知値",1.5,shifted,stack,0,1,25)) return finish();
    ++individual;
    // [個別テスト 3] DfD::_calcDepthMSE: 別の座標でも同じ位置の全チャネルを比較する。
    if (!runCase("個別テスト",3,"別座標",1.5,image,stack,1,0,32)) return finish();
    ++individual;
    // [個別テスト 4] DfD::_calcDepthMSE: ゼロAIFと元画素の既知MSE。
    Eigen::Tensor<double,3> zeros(2,2,2);zeros.setZero();
    if (!runCase("個別テスト",4,"ゼロAIF",1.5,zeros,stack,0,1,84)) return finish();
    ++individual;
    Eigen::Tensor<double,4> single(1,1,1,1);single.setConstant(9);
    Eigen::Tensor<double,3> singleImage=single.chip(0,0);
    Eigen::VectorXd oneFocus(1);oneFocus<<1;
    DfD::FocalStack focused(single,0.05,oneFocus,0.01,1.0);
    // [個別テスト 5] DfD::_calcDepthMSE: 合焦して同じ画素なら誤差0。
    if (!runCase("個別テスト",5,"合焦・一致",1,singleImage,focused,0,0,0)) return finish();
    ++individual;
    // [個別テスト 6] DfD::_calcDepthMSE: 値域最大差255の二乗を返す。
    single.setConstant(255);singleImage.setZero();
    DfD::FocalStack maximum(single,0.05,oneFocus,0.01,1.0);
    if (!runCase("個別テスト",6,"最大誤差",1,singleImage,maximum,0,0,65025)) return finish();
    ++individual;
    // [個別テスト 7] DfD::_calcDepthMSE: 非正方形・非対称入力で座標順とチャネルを区別する。
    Eigen::Tensor<double,4> rectangular(2,2,2,3);
    rectangular.setValues({{{{1,2,3},{4,5,6}},{{7,8,9},{10,11,12}}},{{{0,20,0},{0,0,0}},{{0,40,0},{0,0,0}}}});
    Eigen::Tensor<double,3> rectImage=rectangular.chip(0,0);
    DfD::FocalStack rectStack(rectangular,0.05,focus,0.01,1.0);
    if (!runCase("個別テスト",7,"長方形の座標・チャネル対応",1.5,rectImage,rectStack,0,1,337)) return finish();
    ++individual;
    // [統合テスト 1] DfD::_calcDepthMSE: sigma=2・既定17の実GaussianからMSEへ接続する。
    single.setZero();singleImage.setConstant(9);oneFocus<<2;
    DfD::FocalStack gaussian(single,1,oneFocus,2,0.25);
    if (!runCase("統合テスト",1,"既定17の非自明なGaussian",4,singleImage,gaussian,0,0,0.12824364321614135)) return finish();
    ++integration;
    // [統合テスト 2] DfD::_calcDepthMSE: 別ファイルからサイズを変更した既定値を使用する。
    const int savedSize=DfD::DfDDefaults::maxKernelSize,savedMin=DfD::DfDDefaults::minBlurRadius;
    DfD::DfDDefaults::maxKernelSize=3;DfD::DfDDefaults::minBlurRadius=2;
    bool passed=runCase("統合テスト",2,"サイズ設定の反映",4,singleImage,gaussian,0,0,1.3858249257145004);
    if (passed) ++integration;
    // [統合テスト 3] DfD::_calcDepthMSE: 閾値3では半径2が恒等カーネルになる。
    if (passed) {
        DfD::DfDDefaults::minBlurRadius=3;
        passed=runCase("統合テスト",3,"閾値設定の反映",4,singleImage,gaussian,0,0,81);
        if (passed) ++integration;
    }
    DfD::DfDDefaults::maxKernelSize=savedSize;DfD::DfDDefaults::minBlurRadius=savedMin;
    return finish();
}
