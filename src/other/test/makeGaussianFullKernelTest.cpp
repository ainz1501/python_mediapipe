#include "depthFromDefocus.hpp"
#include <iomanip>
#include <iostream>
#include <type_traits>

namespace {
// 入力準備のみを行い、実FocalStackを構築する。
DfD::FocalStack makeStack(Eigen::Index K,Eigen::Index C,Eigen::Index H,Eigen::Index W) {
    Eigen::Tensor<double,4> images(K,C,H,W);
    for (Eigen::Index k=0;k<K;++k) for (Eigen::Index c=0;c<C;++c)
        for (Eigen::Index y=0;y<H;++y) for (Eigen::Index x=0;x<W;++x)
            images(k,c,y,x)=1+k*C*H*W+c*H*W+y*W+x;
    Eigen::VectorXd focus(K);for(Eigen::Index k=0;k<K;++k) focus(k)=2+k;
    return DfD::FocalStack(images,1,focus,2,0.25);
}
// 表示用・比較用の期待行列を固定重みから組み立てる。
Eigen::MatrixXd square(double a,double b,double c) {
    Eigen::MatrixXd m(4,4);m<<a,b,b,c,b,a,c,b,b,c,a,b,c,b,b,a;return m;
}
// 実関数へ直接入力し、固定行列・入力保持・実行列積を比較する。
bool runCase(const char* category,int number,const char* name,const Eigen::MatrixXd& depth,
             const DfD::FocalStack& stack,const Eigen::MatrixXd& expected,int size=0,
             const Eigen::Tensor<double,3>* aif=nullptr,const Eigen::MatrixXd* expectedBlur=nullptr,
             bool compareLocal=false) {
    std::cout << "\n[" << category << ' ' << number << "] " << name
              << "\n対象関数: DfD::_makeGaussianFullKernel\n概要: " << name << "\n入力 depthMap:\n" << depth
              << "\n入力 focalStack.img(K,C,H,W): (" << stack.img.dimension(0) << ',' << stack.img.dimension(1)
              << ',' << stack.img.dimension(2) << ',' << stack.img.dimension(3) << ")\n";
    for(Eigen::Index k=0;k<stack.img.dimension(0);++k) {
        Eigen::Tensor<double,3> image=stack.img.chip(k,0);
        for(Eigen::Index c=0;c<image.dimension(0);++c) {
            Eigen::Tensor<double,2> matrix=image.chip(c,0);
            std::cout << "K=" << k << ",C=" << c << '\n' << matrix << '\n';
        }
    }
    std::cout << "入力 focalLength=" << stack.focalLength << "\n入力 focusDistance:\n" << stack.focusDistance
              << "\n入力 apertureDiameter=" << stack.apertureDiameter << "、pixelSize=" << stack.pixelSize
              << "\n入力 imageHeight=" << stack.imageHeight << "、imageWidth=" << stack.imageWidth
              << "\n入力 allImg:\n" << stack.allImg << "\n設定 maxKernelSize=" << DfD::DfDDefaults::maxKernelSize
              << "、minBlurRadius=" << DfD::DfDDefaults::minBlurRadius
              << "\nサイズ引数: " << (size?std::to_string(size):"省略")
              << "\n実行したコード: " << (size?"DfD::_makeGaussianFullKernel(depth,stack,size);":"DfD::_makeGaussianFullKernel(depth,stack);")
              << "\n期待条件: MatrixXd(KHW,HW)、有限・非負、rtol=0・atol=1e-4、全入力保持\n期待出力 gaussianFullKernel:\n" << expected << '\n';
    const Eigen::MatrixXd originalDepth=depth;
    const DfD::FocalStack original=stack;
    const auto actual=size?DfD::_makeGaussianFullKernel(depth,stack,size):DfD::_makeGaussianFullKernel(depth,stack);
    static_assert(std::is_same_v<std::remove_cv_t<decltype(actual)>,Eigen::MatrixXd>);
    bool unchanged=depth.rows()==originalDepth.rows() && depth.cols()==originalDepth.cols() && stack.img.dimensions()==original.img.dimensions() &&
        stack.allImg.rows()==original.allImg.rows() && stack.allImg.cols()==original.allImg.cols() &&
        (stack.allImg.array()==original.allImg.array()).all() && stack.focusDistance.size()==original.focusDistance.size() &&
        (stack.focusDistance.array()==original.focusDistance.array()).all() && stack.focalLength==original.focalLength &&
        stack.apertureDiameter==original.apertureDiameter && stack.pixelSize==original.pixelSize &&
        stack.imageHeight==original.imageHeight && stack.imageWidth==original.imageWidth;
    if (depth.rows()==originalDepth.rows() && depth.cols()==originalDepth.cols()) {
        for (Eigen::Index i=0;i<depth.size();++i) if (depth.data()[i]!=originalDepth.data()[i]) unchanged=false;
    }
    if (stack.img.dimensions()==original.img.dimensions()) {
        for (Eigen::Index i=0;i<stack.img.size();++i) if (stack.img.data()[i]!=original.img.data()[i]) unchanged=false;
    }
    const bool shape=actual.rows()==stack.img.dimension(0)*depth.rows()*depth.cols()
        && actual.cols()==depth.rows()*depth.cols() && actual.rows()==expected.rows() && actual.cols()==expected.cols();
    bool passed=shape && actual.allFinite() && (actual.array()>=0).all()
        && (actual-expected).cwiseAbs().maxCoeff()<=1e-4 && unchanged;
    std::cout << "実際の出力 gaussianFullKernel:\n" << actual << "\n入力保持: " << (unchanged?"合格":"不合格") << '\n';
    if (aif) {
        // 通常の画像変形・行列積を行い、各チャネルの画素順を確認する。
        const Eigen::Tensor<double,3> originalAIF=*aif;
        const Eigen::Index C=aif->dimension(0),H=depth.rows(),W=depth.cols();
        Eigen::MatrixXd flat(C,H*W);
        for(Eigen::Index c=0;c<C;++c) for(Eigen::Index y=0;y<H;++y) for(Eigen::Index x=0;x<W;++x)
            flat(c,y*W+x)=(*aif)(c,y,x);
        const Eigen::MatrixXd blur=(actual*flat.transpose()).transpose();
        std::cout << "入力 AIFImage(C,H,W): (" << C << ',' << H << ',' << W << ")\n";
        for(Eigen::Index c=0;c<C;++c) {
            Eigen::Tensor<double,2> matrix=aif->chip(c,0);std::cout << "C=" << c << '\n' << matrix << '\n';
        }
        std::cout << "実行したコード: (gaussianFullKernel * flat.transpose()).transpose();\n実際の出力 blurStack:\n" << blur << '\n';
        if(expectedBlur) {
            std::cout << "期待出力 blurStack:\n" << *expectedBlur << '\n';
            passed=passed && blur.rows()==expectedBlur->rows() && blur.cols()==expectedBlur->cols()
                && (blur-*expectedBlur).cwiseAbs().maxCoeff()<=1e-4;
        }
        if(compareLocal) {
            // 実カーネルと実画素積和へ同じ画像・座標を渡し、行列積との接続を確認する。
            Eigen::MatrixXd local(C,actual.rows());
            for(Eigen::Index k=0;k<stack.img.dimension(0);++k)
                for(Eigen::Index y=0;y<H;++y) for(Eigen::Index x=0;x<W;++x) {
                    const Eigen::MatrixXd kernel=std::get<0>(DfD::_makeGaussianBlurKernel(depth(y,x),stack.focalLength,
                        stack.focusDistance(k),stack.apertureDiameter,stack.pixelSize));
                    local.col(k*H*W+y*W+x)=DfD::_calcBlurPixel(*aif,kernel,x,y);
                }
            std::cout << "実行したコード: DfD::_calcBlurPixel(AIFImage, get<0>(DfD::_makeGaussianBlurKernel(...)), x, y);"
                      << "\n期待出力（実局所積和）:\n" << local << '\n';
            passed=passed && (blur-local).cwiseAbs().maxCoeff()<=1e-4;
        }
        for(Eigen::Index i=0;i<aif->size();++i) passed=passed && aif->data()[i]==originalAIF.data()[i];
    }
    std::cout << "期待出力との比較: " << (passed?"一致":"不一致")
              << "\n[" << category << ' ' << number << "] " << (passed?"合格":"不合格") << '\n';
    return passed;
}
}
int main() {
    std::cout << std::setprecision(17);
    int individual=0,integration=0;
    auto finish=[&]() {
        std::cout << "\n個別テスト: " << individual << "/10件合格\n統合テスト: " << integration
                  << "/3件合格\n異常系テスト: 0/0件（入力チェック省略）\n全体: " << individual+integration << "/13件合格\n";
        if(individual+integration<13) std::cout << "最初の不合格で停止。後続ケースは未実行。\n";
        return individual==10 && integration==3?0:1;
    };
    // 固定期待値は仕様書のDecimal精度60桁による独立計算値。
    const double a=0.0397901351407640180489375107953324402473;
    const double b=0.0351146710151467099239228806481952723506;
    const double c=0.0309885884061440418319224399089744302237;
    Eigen::MatrixXd depth(1,2);depth<<4,2;
    Eigen::MatrixXd rectangularExpected(4,2);rectangularExpected<<a,b,0,1,1,0,0,1;
    DfD::FocalStack horizontal=makeStack(2,2,1,2);
    // [個別テスト 1] DfD::_makeGaussianFullKernel: 横長・画像順・画素別深度。
    if(!runCase("個別テスト",1,"横長・複数画像・既定17",depth,horizontal,rectangularExpected)) return finish();
    ++individual;
    // [個別テスト 2] DfD::_makeGaussianFullKernel: 縦長の画像内配置。
    Eigen::MatrixXd verticalDepth(2,1);verticalDepth<<4,2;
    DfD::FocalStack vertical=makeStack(2,2,2,1);
    if(!runCase("個別テスト",2,"縦長画像の行優先配置",verticalDepth,vertical,rectangularExpected)) return finish();
    ++individual;
    DfD::FocalStack squareStack=makeStack(1,2,2,2);
    Eigen::MatrixXd squareDepth=Eigen::MatrixXd::Constant(2,2,4);
    const Eigen::MatrixXd expected=square(a,b,c);
    // [個別テスト 3] DfD::_makeGaussianFullKernel: 固定4×4行列で画像外除外・再正規化なしを確認。
    if(!runCase("個別テスト",3,"2次元配置・境界重み",squareDepth,squareStack,expected)) return finish();
    ++individual;
    // [個別テスト 4] DfD::_makeGaussianFullKernel: 合焦なら単位行列。
    if(!runCase("個別テスト",4,"合焦時の単位行列",Eigen::MatrixXd::Constant(2,2,2),squareStack,Eigen::MatrixXd::Identity(4,4))) return finish();
    ++individual;
    // [個別テスト 5] DfD::_makeGaussianFullKernel: 1画素でも中心値を再正規化しない。
    DfD::FocalStack single=makeStack(1,1,1,1);
    if(!runCase("個別テスト",5,"1画素の非ゼロGaussian",Eigen::MatrixXd::Constant(1,1,4),single,Eigen::MatrixXd::Constant(1,1,a))) return finish();
    ++individual;
    // [個別テスト 6] DfD::_makeGaussianFullKernel: チャネル数と画像値に依存しない。
    Eigen::Tensor<double,4> full(1,3,2,2);full.setConstant(255);
    Eigen::VectorXd focus(1);focus<<2;DfD::FocalStack channels(full,1,focus,2,0.25);
    if(!runCase("個別テスト",6,"3チャネル・画像値255",squareDepth,channels,expected)) return finish();
    ++individual;
    const Eigen::MatrixXd small=square(0.1308011838638283,0.11543163961422663,0.10186806441981629);
    // [個別テスト 7] DfD::_makeGaussianFullKernel: サイズ3を明示して正規化範囲も確認。
    if(!runCase("個別テスト",7,"サイズ3の明示指定",squareDepth,squareStack,small,3)) return finish();
    ++individual;
    // [個別テスト 8] DfD::_makeGaussianFullKernel: 最小サイズ1。
    if(!runCase("個別テスト",8,"サイズ1の境界",squareDepth,squareStack,Eigen::MatrixXd::Identity(4,4),1)) return finish();
    ++individual;
    // [個別テスト 9] DfD::_makeGaussianFullKernel: 既定サイズ17の明示指定。
    if(!runCase("個別テスト",9,"サイズ17の明示指定",squareDepth,squareStack,expected,17)) return finish();
    ++individual;
    // [個別テスト 10] DfD::_makeGaussianFullKernel: 外部ファイルからの公開設定変更と明示指定の優先。
    const int savedSize=DfD::DfDDefaults::maxKernelSize,savedMin=DfD::DfDDefaults::minBlurRadius;
    DfD::DfDDefaults::maxKernelSize=3;
    bool passed=runCase("個別テスト",10,"変更した既定サイズ3",squareDepth,squareStack,small);
    if(passed) passed=runCase("個別テスト",10,"明示17が設定3に優先",squareDepth,squareStack,expected,17);
    DfD::DfDDefaults::minBlurRadius=3;
    if(passed) passed=runCase("個別テスト",10,"変更した既定閾値3",squareDepth,squareStack,Eigen::MatrixXd::Identity(4,4));
    DfD::DfDDefaults::maxKernelSize=savedSize;DfD::DfDDefaults::minBlurRadius=savedMin;
    if(!passed) return finish();
    ++individual;
    // [統合テスト 1] DfD::_makeGaussianFullKernel: 2チャネルの行列積を手計算値と比較。
    Eigen::Tensor<double,3> aif(2,1,2);aif.setValues({{{1,2}},{{3,4}}});
    Eigen::MatrixXd expectedBlur(2,4);expectedBlur<<0.11001947717105744,2,1,2,0.2598290894828789,4,3,4;
    if(!runCase("統合テスト",1,"チャネル別ボケ生成",depth,horizontal,rectangularExpected,0,&aif,&expectedBlur)) return finish();
    ++integration;
    // [統合テスト 2] DfD::_makeGaussianFullKernel: 実局所カーネル・calcBlurPixelとの整合性。
    Eigen::Tensor<double,3> squareAIF=squareStack.img.chip(0,0);
    if(!runCase("統合テスト",2,"局所積和と行列積の一致",squareDepth,squareStack,expected,0,&squareAIF,nullptr,true)) return finish();
    ++integration;
    // [統合テスト 3] DfD::_makeGaussianFullKernel: 実optimizeDepthMapの結果をそのまま入力する。
    Eigen::Tensor<double,4> identityImages(1,1,2,2);identityImages.setValues({{{{1,2},{3,4}}}});
    Eigen::Tensor<double,3> identityAIF=identityImages.chip(0,0);focus<<1;
    DfD::FocalStack identityStack(identityImages,0.05,focus,0.01,1);
    const auto depthResult=DfD::_optimizeDepthMap(identityAIF,identityStack);
    const Eigen::MatrixXd& optimized=std::get<0>(depthResult);
    const Eigen::MatrixXd expectedDepth=Eigen::MatrixXd::Constant(2,2,0.13819660112501053);
    std::cout << "\n統合3の入力準備: DfD::_optimizeDepthMap(identityAIF,identityStack);\n期待深度:\n" << expectedDepth
              << "\n実際の深度:\n" << optimized << '\n';
    if(optimized.rows()!=2 || optimized.cols()!=2 || !optimized.allFinite() || (optimized-expectedDepth).cwiseAbs().maxCoeff()>1e-4) {
        std::cout << "[統合テスト 3] 深度の比較不一致・不合格\n";return finish();
    }
    Eigen::MatrixXd identityBlur(1,4);identityBlur<<1,2,3,4;
    if(!runCase("統合テスト",3,"深度更新からカーネル生成",optimized,identityStack,Eigen::MatrixXd::Identity(4,4),0,&identityAIF,&identityBlur)) return finish();
    ++integration;
    return finish();
}
