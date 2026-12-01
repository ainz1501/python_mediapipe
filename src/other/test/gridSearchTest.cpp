#include "depthFromDefocus.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <type_traits>
#include <string>

namespace {
// 入力を表示して実関数へ直接渡し、固定期待区間・全候補MSE・入力保持を確認する。
bool runCase(const char* category, int number, const char* name,
             const Eigen::Tensor<double,3>& image, const DfD::FocalStack& stack,
             Eigen::Index y, Eigen::Index x, int size, double near, double far, int count,
             double expectedNear, double expectedFar, const Eigen::VectorXd& expectedMSE,
             bool omit = false, int expectedBest = -1) {
    std::cout << '\n' << '[' << category << ' ' << number << "] " << name
              << "\n対象関数: DfD::_gridSearch\n概要: 全候補の実MSEと隣接候補区間を固定期待値と比較\n"
              << "入力 AIFImage(C,H,W): (" << image.dimension(0) << ',' << image.dimension(1) << ',' << image.dimension(2) << ")\n";
    for (Eigen::Index c=0; c<image.dimension(0); ++c) {
        Eigen::Tensor<double,2> matrix = image.chip(c,0); std::cout << "C=" << c << '\n' << matrix << '\n';
    }
    std::cout << "入力 focalStack.img(K,C,H,W): (" << stack.img.dimension(0) << ',' << stack.img.dimension(1)
              << ',' << stack.img.dimension(2) << ',' << stack.img.dimension(3) << ")\n";
    for (Eigen::Index k=0; k<stack.img.dimension(0); ++k) {
        Eigen::Tensor<double,3> item = stack.img.chip(k,0);
        for (Eigen::Index c=0; c<item.dimension(0); ++c) {
            Eigen::Tensor<double,2> matrix = item.chip(c,0); std::cout << "K=" << k << ",C=" << c << '\n' << matrix << '\n';
        }
    }
    std::cout << "入力 focalLength: " << stack.focalLength << "\n入力 focusDistance:\n" << stack.focusDistance
              << "\n入力 apertureDiameter: " << stack.apertureDiameter << "\n入力 pixelSize: " << stack.pixelSize
              << "\n入力 imageHeight: " << stack.imageHeight << "、imageWidth: " << stack.imageWidth
              << "\n入力 allImg:\n" << stack.allImg << "\n入力 y=" << y << "、x=" << x
              << "、maxKernelSize=" << size << "、near=" << near << "、far=" << far << "、SamplingNum=" << count
              << (omit ? "（末尾4引数省略）\n" : "（明示指定）\n")
              << "実行したコード: " << (omit ? "DfD::_gridSearch(image,stack,y,x);\n" : "DfD::_gridSearch(image,stack,y,x,size,near,far,count);\n")
              << "期待条件: double,double,VectorXd,VectorXd、候補数一致、有限非負、探索範囲内、rtol=0・atol=1e-4、全入力保持\n"
              << "期待出力 optNear: " << expectedNear << "、optFar: " << expectedFar
              << "\n期待出力 MSEResult:\n" << expectedMSE << '\n';
    const Eigen::Tensor<double,3> originalImage = image;
    const DfD::FocalStack original = stack;
    const auto [optNear,optFar,focalPixels,blurPixels,mse,depthSamples] = omit ? DfD::_gridSearch(image,stack,y,x) : DfD::_gridSearch(image,stack,y,x,size,near,far,count);
    static_assert(std::is_same_v<std::remove_cv_t<decltype(optNear)>,double>);
    static_assert(std::is_same_v<std::remove_cv_t<decltype(optFar)>,double>);
    static_assert(std::is_same_v<std::remove_cv_t<decltype(mse)>,Eigen::VectorXd>);
    static_assert(std::is_same_v<std::remove_cv_t<decltype(depthSamples)>,Eigen::VectorXd>);
    // 既知の候補配列を用意し、全要素とMSEとのインデックス対応を確認する。
    Eigen::VectorXd expectedDepths(count);
    for (int i=0;i<count;++i) {
        if (count==100) expectedDepths(i)=static_cast<double>(i+1)/10.0;
        else if (count==2) expectedDepths(i)=1.0+2.0*i;
        else expectedDepths(i)=i+1;
    }
    bool depthsMatch=depthSamples.size()==count && depthSamples.size()==mse.size() && depthSamples.allFinite();
    if (depthsMatch) {
        depthsMatch=((depthSamples-expectedDepths).array().abs()<=1e-4).all() &&
                    depthSamples(0)==near && depthSamples(count-1)==far;
        for (int i=1;i<count;++i) if (!(depthSamples(i)>depthSamples(i-1))) depthsMatch=false;
    }
    std::cout << "期待出力 depthSamples:\n" << expectedDepths << "\n実際の出力 depthSamples:\n" << depthSamples << '\n';
    static_assert(std::is_same_v<std::remove_cv_t<decltype(focalPixels)>,Eigen::MatrixXd>);
    static_assert(std::is_same_v<std::remove_cv_t<decltype(blurPixels)>,Eigen::MatrixXd>);
    // 最終候補のK×C行列を固定期待値と比較する。最適候補の値とは区別する。
    Eigen::MatrixXd expectedFocal,expectedBlur;
    if (std::string(category)=="個別テスト") {
        if (number==5) {
            expectedFocal.resize(2,2);expectedFocal<<2,8,20,40;
            expectedBlur.resize(2,2);expectedBlur<<2,8,2,8;
        } else if (number>=6 && number<=8) {
            const double lastPixels[]={1.0058722558643327,1.023643889457404,9};
            expectedFocal=Eigen::MatrixXd::Constant(1,1,9);
            expectedBlur=Eigen::MatrixXd::Constant(1,1,lastPixels[number-6]);
        } else {
            expectedFocal.resize(2,2);expectedFocal<<2,6,10,14;
            expectedBlur.resize(2,2);expectedBlur<<2,6,2,6;
        }
    } else if (number==1) {
        expectedFocal.resize(2,1);expectedFocal<<2,4;
        expectedBlur.resize(2,1);expectedBlur<<1.2994808675949028,6;
    } else {
        const double centers[]={1.000185198045466,1.0046376702720943,1.1208086804222452};
        expectedFocal=Eigen::MatrixXd::Constant(1,1,centers[number-2]);
        expectedBlur=Eigen::MatrixXd::Constant(1,1,1.1208086804222452);
    }
    bool pixelsMatch=focalPixels.rows()==stack.img.dimension(0) && focalPixels.cols()==stack.img.dimension(1) &&
        focalPixels.rows()==expectedFocal.rows() && focalPixels.cols()==expectedFocal.cols() &&
        blurPixels.rows()==expectedBlur.rows() && blurPixels.cols()==expectedBlur.cols();
    if (pixelsMatch) {
        pixelsMatch=focalPixels.allFinite() && blurPixels.allFinite() &&
            (focalPixels.array()>=0).all() && (focalPixels.array()<=255).all() &&
            (blurPixels.array()>=0).all() && (blurPixels.array()<=255).all() &&
            ((focalPixels-expectedFocal).array().abs()<=1e-4).all() &&
            ((blurPixels-expectedBlur).array().abs()<=1e-4).all();
    }
    std::cout << "期待出力 focalPixels:\n" << expectedFocal << "\n実際の出力 focalPixels:\n" << focalPixels
              << "\n期待出力 blurPixels（最終候補）:\n" << expectedBlur
              << "\n実際の出力 blurPixels:\n" << blurPixels << '\n';
    // shape確認後、丸めずに全候補MSEと固定期待値を比較する。
    bool passed = mse.size()==count && mse.size()==expectedMSE.size() && mse.allFinite() &&
        (mse.array()>=0).all() && std::isfinite(optNear) && std::isfinite(optFar) &&
        near<=optNear && optNear<optFar && optFar<=far &&
        std::abs(optNear-expectedNear)<=1e-4 && std::abs(optFar-expectedFar)<=1e-4;
    if (passed) passed = ((mse-expectedMSE).array().abs()<=1e-4).all();
    if (mse.size()>0 && expectedBest>=0) {
        Eigen::Index best; mse.minCoeff(&best); passed = passed && best==expectedBest;
        std::cout << "期待する最小候補インデックス: " << expectedBest << "、実際: " << best << '\n';
    }
    // 画像とFocalStackの画像・光学値・派生プロパティが全て保持されることを確認する。
    bool unchanged = image.dimensions()==originalImage.dimensions() && stack.img.dimensions()==original.img.dimensions() &&
        stack.allImg.rows()==original.allImg.rows() && stack.allImg.cols()==original.allImg.cols() &&
        (stack.allImg.array()==original.allImg.array()).all() &&
        stack.focusDistance.size()==original.focusDistance.size() && (stack.focusDistance.array()==original.focusDistance.array()).all() &&
        stack.focalLength==original.focalLength && stack.apertureDiameter==original.apertureDiameter && stack.pixelSize==original.pixelSize &&
        stack.imageHeight==original.imageHeight && stack.imageWidth==original.imageWidth;
    if (image.dimensions()==originalImage.dimensions()) {
        for (Eigen::Index i=0;i<image.size();++i) if (image.data()[i]!=originalImage.data()[i]) unchanged=false;
    }
    if (stack.img.dimensions()==original.img.dimensions()) {
        for (Eigen::Index i=0;i<stack.img.size();++i) if (stack.img.data()[i]!=original.img.data()[i]) unchanged=false;
    }
    passed = passed && unchanged && depthsMatch && pixelsMatch;
    std::cout << "実際の出力 optNear: " << optNear << "、optFar: " << optFar << "\n実際の出力 MSEResult:\n" << mse
              << "\n入力保持: " << (unchanged?"合格":"不合格") << "\n期待出力との比較: " << (passed?"一致":"不一致")
              << "\n[" << category << ' ' << number << "] " << (passed?"合格":"不合格") << '\n';
    return passed;
}
}

int main() {
    std::cout << std::setprecision(17);
    int individual=0,integration=0;
    auto finish=[&]() {
        std::cout << "\n個別テスト: " << individual << "/9件合格\n統合テスト: " << integration << "/4件合格\n"
                  << "異常系テスト: 0/0件（入力チェック省略）\n全体: " << individual+integration << "/13件合格\n";
        if (individual+integration<13) std::cout << "最初の不合格で停止。後続ケースは未実行。\n";
        return individual==9 && integration==4 ? 0:1;
    };
    Eigen::Tensor<double,4> images(2,2,2,2);
    images.setValues({{{{1,2},{3,4}},{{5,6},{7,8}}},{{{9,10},{11,12}},{{13,14},{15,16}}}});
    Eigen::Tensor<double,3> image=images.chip(0,0);
    Eigen::VectorXd focus(2);focus<<1,2;
    DfD::FocalStack stack(images,0.05,focus,0.01,1.0);
    // [個別テスト 1] DfD::_gridSearch: 既定省略・全候補同点で先頭を選ぶ。
    if (!runCase("個別テスト",1,"既定条件と同点時の先頭優先",image,stack,0,1,17,0.1,10,100,0.1,0.2,Eigen::VectorXd::Constant(100,32),true,0)) return finish();
    ++individual;
    // [個別テスト 2] DfD::_gridSearch: 同じ既定条件を明示指定する。
    if (!runCase("個別テスト",2,"既定条件の明示指定",image,stack,0,1,17,0.1,10,100,0.1,0.2,Eigen::VectorXd::Constant(100,32),false,0)) return finish();
    ++individual;
    // [個別テスト 3] DfD::_gridSearch: 指定候補[1,2,3]を全て評価する。
    if (!runCase("個別テスト",3,"3候補の同点",image,stack,0,1,3,1,3,3,1,2,Eigen::VectorXd::Constant(3,32),false,0)) return finish();
    ++individual;
    // [個別テスト 4] DfD::_gridSearch: 最小候補数2とサイズ1。
    if (!runCase("個別テスト",4,"候補数2・カーネル1",image,stack,0,1,1,1,3,2,1,3,Eigen::VectorXd::Constant(2,32),false,0)) return finish();
    ++individual;
    // [個別テスト 5] DfD::_gridSearch: 非正方形・非対称な画像でx,yとチャネル対応を確認する。
    Eigen::Tensor<double,4> rectangular(2,2,2,3);
    rectangular.setValues({{{{1,2,3},{4,5,6}},{{7,8,9},{10,11,12}}},{{{0,20,0},{0,0,0}},{{0,40,0},{0,0,0}}}});
    Eigen::Tensor<double,3> rectImage=rectangular.chip(0,0);
    DfD::FocalStack rectStack(rectangular,0.05,focus,0.01,1.0);
    if (!runCase("個別テスト",5,"長方形画像の座標・チャネル対応",rectImage,rectStack,0,1,3,1,3,3,1,2,Eigen::VectorXd::Constant(3,337),false,0)) return finish();
    ++individual;
    // [個別テスト 6〜8] DfD::_gridSearch: 合焦候補が先頭・内部・末尾となる実入力。
    const double focusValues[]={1,2,3}, focalValues[]={0.5,1,1};
    const double expectedCosts[3][3]={{0,63.83279108762968,63.90607838955961},
        {63.95829942935352,0,63.62225680219021},{63.95829942935352,63.324672520309605,0}};
    const double lows[]={1,1,2}, highs[]={2,3,3};
    Eigen::Tensor<double,4> single(1,1,1,1);single.setConstant(9);
    Eigen::Tensor<double,3> singleImage=single.chip(0,0);
    for (int i=0;i<3;++i) {
        Eigen::VectorXd oneFocus(1),expected(3);oneFocus<<focusValues[i];expected<<expectedCosts[i][0],expectedCosts[i][1],expectedCosts[i][2];
        DfD::FocalStack focused(single,focalValues[i],oneFocus,8,0.25);
        if (!runCase("個別テスト",6+i,"唯一の最小MSEと区間分岐",singleImage,focused,0,0,3,1,3,3,lows[i],highs[i],expected,false,i)) return finish();
        ++individual;
    }
    // [個別テスト 9] DfD::_gridSearch: 別ファイルからの公開設定変更を省略引数へ反映する。
    const int savedSize=DfD::DfDDefaults::maxKernelSize, savedCount=DfD::DfDDefaults::depthSamplingNum;
    const double savedNear=DfD::DfDDefaults::nearDepth,savedFar=DfD::DfDDefaults::farDepth;
    DfD::DfDDefaults::maxKernelSize=1;DfD::DfDDefaults::nearDepth=1;
    DfD::DfDDefaults::farDepth=3;DfD::DfDDefaults::depthSamplingNum=2;
    const bool runtimePassed=runCase("個別テスト",9,"実行中の既定設定変更",image,stack,0,1,1,1,3,2,1,3,Eigen::VectorXd::Constant(2,32),true,0);
    DfD::DfDDefaults::maxKernelSize=savedSize;DfD::DfDDefaults::nearDepth=savedNear;
    DfD::DfDDefaults::farDepth=savedFar;DfD::DfDDefaults::depthSamplingNum=savedCount;
    if (!runtimePassed) return finish();
    ++individual;
    // [統合テスト 1] DfD::_gridSearch: 実カーネル・ボケ画素・MSEの既知出力と最小区間を確認する。
    Eigen::Tensor<double,4> optical(2,1,1,2);optical.setValues({{{{1,2}}},{{{3,4}}}});
    Eigen::Tensor<double,3> opticalImage(1,1,2);opticalImage.setValues({{{5,6}}});
    DfD::FocalStack opticalStack(optical,0.5,focus,1,0.125);
    Eigen::VectorXd opticalExpected(3);opticalExpected<<10,2.2035441384018838,2.2453635274327951;
    if (!runCase("統合テスト",1,"光学式から候補比較までの接続",opticalImage,opticalStack,0,1,3,1,3,3,1,3,opticalExpected,false,1)) return finish();
    ++integration;
    // [統合テスト 2〜4] DfD::_gridSearch: 3×3画像の深度1・3・5の既知ボケ画像を比較する。
    // 入力値は独立Decimal計算（60桁）で作成し、対象の生成結果を流用しない。
    const double fixtures[3][3]={{0.9999074074076059,1.0000462930810277,1.000185198045466},{0.9976851882869853,1.001155394144991,1.0046376702720943},{0.9421783884983551,1.0276194413960835,1.1208086804222452}};
    const double candidateCenters[]={1.0001851980454657,1.0011579098027854,1.0046376702720943,1.0186473152595836,1.1208086804222452};
    const int bestIndices[]={0,2,4};
    const double regionNear[]={1,2,4},regionFar[]={2,4,5};
    Eigen::Tensor<double,3> impulse(1,3,3);impulse.setZero();impulse(0,1,1)=9;
    for (int i=0;i<3;++i) {
        const double a=fixtures[i][0],b=fixtures[i][1],center=fixtures[i][2];
        Eigen::Tensor<double,4> blurred(1,1,3,3);blurred.setValues({{{{a,b,a},{b,center,b},{a,b,a}}}});
        Eigen::VectorXd oneFocus(1);oneFocus<<6;
        DfD::FocalStack blurredStack(blurred,1,oneFocus,30,0.25);
        Eigen::VectorXd expected(5);
        for (int j=0;j<5;++j) expected(j)=(candidateCenters[j]-center)*(candidateCenters[j]-center);
        if (!runCase("統合テスト",2+i,"3×3既知ボケ画像の最小候補",impulse,blurredStack,1,1,3,1,5,5,
                     regionNear[i],regionFar[i],expected,false,bestIndices[i])) return finish();
        ++integration;
    }
    return finish();
}
