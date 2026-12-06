#include "depthFromDefocus.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {
// 入力準備のみを行い、実際のFocalStackを構築する。
DfD::FocalStack stack(Eigen::Index K,Eigen::Index C,Eigen::Index H,Eigen::Index W) {
    Eigen::Tensor<double,4> images(K,C,H,W);
    for(Eigen::Index k=0;k<K;++k) for(Eigen::Index c=0;c<C;++c)
        for(Eigen::Index y=0;y<H;++y) for(Eigen::Index x=0;x<W;++x) images(k,c,y,x)=1+k*C*H*W+c*H*W+y*W+x;
    Eigen::VectorXd focus(K);for(Eigen::Index k=0;k<K;++k) focus(k)=k+1;
    return DfD::FocalStack(images,0.05,focus,0.01,1);
}
Eigen::Tensor<double,3> image(Eigen::Index C,Eigen::Index H,Eigen::Index W,double start) {
    Eigen::Tensor<double,3> t(C,H,W);
    for(Eigen::Index c=0;c<C;++c) for(Eigen::Index y=0;y<H;++y) for(Eigen::Index x=0;x<W;++x) t(c,y,x)=start+c*H*W+y*W+x;
    return t;
}
void show(const char* name,const Eigen::Tensor<double,3>& t) {
    std::cout << name << " shape=(" << t.dimension(0) << ',' << t.dimension(1) << ',' << t.dimension(2) << ")\n";
    for(Eigen::Index c=0;c<t.dimension(0);++c) {Eigen::Tensor<double,2> m=t.chip(c,0);std::cout<<"C="<<c<<'\n'<<m<<'\n';}
}
bool equal(const Eigen::Tensor<double,3>& a,const Eigen::Tensor<double,3>& b) {
    if(a.dimensions()!=b.dimensions()) return false;
    for(Eigen::Index i=0;i<a.size();++i) if(a.data()[i]!=b.data()[i]) return false;
    return true;
}
// 実主関数へ直接入力し、既知解・深度条件・返却後の実ボケ生成を確認する。
bool run(const char* category,int number,const char* name,const Eigen::Tensor<double,3>& input, const DfD::FocalStack& s,const Eigen::Tensor<double,3>& expected,double expectedMSE,double expectedDepth=-1,int expectedIterations=100) {
    std::cout<<"\n["<<category<<' '<<number<<"] "<<name<<"\n対象関数: DfD::_alternatingMinimization\n概要: "<<name<<'\n';
    show("入力 initialAIFImage",input);
    for(Eigen::Index k=0;k<s.img.dimension(0);++k) {Eigen::Tensor<double,3> t=s.img.chip(k,0);std::cout<<"入力焦点画像 K="<<k<<'\n';show("img",t);}
    std::cout<<"入力 allImg:\n"<<s.allImg<<"\n入力焦点距離="<<s.focalLength<<"、開口径="<<s.apertureDiameter<<"、画素幅="<<s.pixelSize
             <<"\n入力合焦距離:\n"<<s.focusDistance<<"\n入力 imageHeight="<<s.imageHeight<<"、imageWidth="<<s.imageWidth
             <<"\n設定 初回回数="<<DfD::DfDDefaults::fistaInitialIterationTimes<<"、epoch="<<DfD::DfDDefaults::epoch
             <<"、goalMSE="<<DfD::DfDDefaults::goalMSE<<"、倍率="<<DfD::DfDDefaults::fistaIterationMagnification
             <<"\n実行コード: DfD::_alternatingMinimization(input,stack);\n期待条件: tuple(depthMap,AIFImage,I,blurStack,MSE,GSSiterationMap)、有限、深度は既定探索範囲内、画像[0,255]、入力保持、rtol=0,atol=1e-4\n";
    if(expectedDepth>=0) std::cout<<"期待出力 深度全要素: "<<expectedDepth<<'\n';
    else std::cout<<"期待出力 深度: shape(H,W)、有限・[0.1,10]\n";
    show("期待出力 AIFImage",expected);
    const auto before=input;const DfD::FocalStack original=s;
    const auto result=DfD::_alternatingMinimization(input,s);
    static_assert(std::is_same_v<std::remove_cv_t<decltype(result)>,std::tuple<Eigen::MatrixXd,Eigen::Tensor<double,3>,Eigen::MatrixXd,Eigen::MatrixXd,double,Eigen::MatrixXd>>);
    const auto& depth=std::get<0>(result);const auto& actual=std::get<1>(result);
    const auto& outI=std::get<2>(result);const auto& outBlur=std::get<3>(result);const double outMSE=std::get<4>(result);
    std::cout<<"実際の返却I:\n"<<outI<<"\n実際の返却blurStack:\n"<<outBlur<<"\n実際の返却MSE: "<<outMSE<<'\n';
    std::cout<<"実際の出力 depthMap:\n"<<depth<<'\n';show("実際の出力 AIFImage",actual);
    const Eigen::Index K=s.img.dimension(0),C=s.img.dimension(1),H=s.img.dimension(2),W=s.img.dimension(3);
    // 第6戻り値は最終深度更新の反復回数。固定期待行列と整数値を完全比較する。
    const auto& iterationMap=std::get<5>(result);
    const Eigen::MatrixXd expectedMap=Eigen::MatrixXd::Constant(H,W,expectedIterations);
    std::cout << "期待出力 GSSiterationMap:\n" << expectedMap << "\n実際の出力 GSSiterationMap:\n" << iterationMap << '\n';
    bool passed=iterationMap.rows()==H && iterationMap.cols()==W && iterationMap.allFinite()
        && (iterationMap.array()==expectedMap.array()).all() && depth.rows()==H && depth.cols()==W && depth.allFinite() && (depth.array()>=0.1).all() && (depth.array()<=10).all()
        && actual.dimensions()==expected.dimensions() && actual.dimensions()==input.dimensions();
    if(expectedDepth>=0) passed=passed && (depth.array()-expectedDepth).abs().maxCoeff()<=1e-4;
    if(passed) for(Eigen::Index i=0;i<actual.size();++i) passed=passed && std::isfinite(actual.data()[i])
        && actual.data()[i]>=0 && actual.data()[i]<=255 && std::abs(actual.data()[i]-expected.data()[i])<=1e-4;
    // 返却後の追加検証として実カーネル・行列積・MSEを比較する。関数内部は書き換えない。
    const Eigen::MatrixXd A=DfD::_makeGaussianFullKernel(depth,s);
    Eigen::MatrixXd expectedA=Eigen::MatrixXd::Zero(K*H*W,H*W);
    for(Eigen::Index k=0;k<K;++k) expectedA.middleRows(k*H*W,H*W).setIdentity();
    Eigen::MatrixXd I(C,H*W),expectedI(C,H*W);
    for(Eigen::Index c=0;c<C;++c) for(Eigen::Index y=0;y<H;++y) for(Eigen::Index x=0;x<W;++x) {
        I(c,y*W+x)=actual(c,y,x);expectedI(c,y*W+x)=expected(c,y,x);
    }
    const Eigen::MatrixXd blurStack=(A*I.transpose()).transpose();
    const Eigen::MatrixXd expectedBlur=expectedI.replicate(1,K);
    const double MSE=std::get<0>(DfD::_calcMSE(blurStack,s.allImg));
    std::cout<<"追加検証コード: A=DfD::_makeGaussianFullKernel(depth,stack); blurStack=(A*I.transpose()).transpose(); get<0>(DfD::_calcMSE(blurStack,allImg));\n期待A:\n"<<expectedA<<"\n実際A:\n"<<A
             <<"\n期待I:\n"<<expectedI<<"\n実際I:\n"<<I<<"\n期待blurStack:\n"<<expectedBlur<<"\n実際blurStack:\n"<<blurStack
             <<"\n期待MSE: "<<expectedMSE<<"\n実際MSE: "<<MSE<<'\n';
    passed=passed && A.rows()==expectedA.rows() && A.cols()==expectedA.cols() && (A-expectedA).cwiseAbs().maxCoeff()<=1e-4
        && (I-expectedI).cwiseAbs().maxCoeff()<=1e-4 && blurStack.rows()==C && blurStack.cols()==K*H*W
        && (blurStack-expectedBlur).cwiseAbs().maxCoeff()<=1e-4 && std::isfinite(MSE) && std::abs(MSE-expectedMSE)<=1e-4;
    // 関数が実際に返した最終内部行列とMSEを固定期待値へ直接比較する。
    passed=passed && outI.rows()==C && outI.cols()==H*W && outBlur.rows()==C && outBlur.cols()==K*H*W
        && outI.allFinite() && outBlur.allFinite() && std::isfinite(outMSE)
        && (outI-expectedI).cwiseAbs().maxCoeff()<=1e-4 && (outBlur-expectedBlur).cwiseAbs().maxCoeff()<=1e-4
        && std::abs(outMSE-expectedMSE)<=1e-4 && (outI-I).cwiseAbs().maxCoeff()<=1e-4
        && (outBlur-blurStack).cwiseAbs().maxCoeff()<=1e-4 && std::abs(outMSE-MSE)<=1e-4;
    passed=passed && equal(input,before) && s.img.dimensions()==original.img.dimensions()
        && s.allImg.rows()==original.allImg.rows() && s.allImg.cols()==original.allImg.cols() && (s.allImg.array()==original.allImg.array()).all()
        && s.focusDistance.size()==original.focusDistance.size() && (s.focusDistance.array()==original.focusDistance.array()).all()
        && s.focalLength==original.focalLength && s.apertureDiameter==original.apertureDiameter && s.pixelSize==original.pixelSize
        && s.imageHeight==original.imageHeight && s.imageWidth==original.imageWidth;
    for(Eigen::Index i=0;i<s.img.size();++i) passed=passed && s.img.data()[i]==original.img.data()[i];
    std::cout<<"期待出力との比較: "<<(passed?"一致":"不一致")<<"\n["<<category<<' '<<number<<"] "<<(passed?"合格":"不合格")<<'\n';return passed;
}
}
int main() {
    std::cout<<std::setprecision(17);int individual=0,integration=0;
    auto finish=[&]() {
        std::cout<<"\n個別テスト: "<<individual<<"/7件合格\n統合テスト: "<<integration<<"/1件合格\n異常系テスト: 0/0件（入力チェック省略）\n全体: "<<individual+integration<<"/8件合格\n";
        if(individual+integration<8) std::cout<<"最初の不合格で停止。後続は未実行。\n";
        return individual==7&&integration==1?0:1;
    };
    DfD::FocalStack base=stack(2,2,1,2);auto input=image(2,1,2,9),mean=image(2,1,2,3);
    // [個別テスト 1] DfD::_alternatingMinimization: MSE=4の平均画像で上限の処理を実行。
    if(!run("個別テスト",1,"2画像2チャネルの平均",input,base,mean,4)) return finish();++individual;
    // [個別テスト 2] DfD::_alternatingMinimization: 単一画像の境界画素を復元。
    Eigen::Tensor<double,4> edge(1,1,1,2);edge.setValues({{{{0,255}}}});Eigen::VectorXd focus(1);focus<<1;
    DfD::FocalStack edgeStack(edge,0.05,focus,0.01,1);Eigen::Tensor<double,3> edgeImage=edge.chip(0,0);
    if(!run("個別テスト",2,"0と255の境界",edgeImage,edgeStack,edgeImage,0,0.13819660112501053,1)) return finish();++individual;
    // [個別テスト 3] DfD::_alternatingMinimization: 別初期画像から同じ平均を得る。
    if(!run("個別テスト",3,"別の初期AIF画像",image(2,1,2,20),base,mean,4)) return finish();++individual;
    // [個別テスト 4] DfD::_alternatingMinimization: 縦長でも画像順を保持。
    if(!run("個別テスト",4,"縦長の画素対応",image(2,2,1,9),stack(2,2,2,1),image(2,2,1,3),4)) return finish();++individual;
    // [個別テスト 5] DfD::_alternatingMinimization: 初回の深度を保持したままMSE=0で終了。
    if(!run("個別テスト",5,"2次元画像の初回終了",image(2,2,2,9),stack(1,2,2,2),image(2,2,2,1),0,0.1)) return finish();++individual;
    // [個別テスト 6] DfD::_alternatingMinimization: ゼロ1画素の実MSE終了。
    Eigen::Tensor<double,4> zero(1,1,1,1);zero.setZero();DfD::FocalStack zeroStack(zero,0.05,focus,0.01,1);
    Eigen::Tensor<double,3> zeroImage=zero.chip(0,0);
    if(!run("個別テスト",6,"ゼロ1画素",zeroImage,zeroStack,zeroImage,0,0.13819660112501053,1)) return finish();++individual;
    // [個別テスト 7] DfD::_optimizeAIFImage: 非自明なカーネルの正規方程式の既知解。
    Eigen::MatrixXd A(4,2);A<<1,0,0,1,0.5,0.5,0.25,0.75;
    Eigen::Tensor<double,3> expected(2,1,2);expected.setValues({{{82.0/35,154.0/35}},{{152.0/35,224.0/35}}});
    std::cout<<"\n[個別テスト 7] 正規方程式の既知解\n対象関数: DfD::_optimizeAIFImage\n概要: 実AIF更新と次回回数を比較\n入力 A:\n"<<A<<"\n入力 allImg:\n"<<base.allImg<<'\n';show("入力画像",input);
    std::cout<<"入力 iterationTimes=200\n実行コード: DfD::_optimizeAIFImage(A,base,input,200);\n期待条件: 既知画像と次回210、rtol=0・atol=1e-4\n";show("期待画像",expected);
    const auto updated=DfD::_optimizeAIFImage(A,base,input,200);const auto& actual=std::get<0>(updated);show("実際画像",actual);
    bool passed=actual.dimensions()==expected.dimensions() && std::get<1>(updated)==210;
    if(passed) for(Eigen::Index i=0;i<actual.size();++i) passed=passed && std::isfinite(actual.data()[i]) && actual.data()[i]>=0 && actual.data()[i]<=255 && std::abs(actual.data()[i]-expected.data()[i])<=1e-4;
    std::cout<<"期待次回回数: 210\n実際次回回数: "<<std::get<1>(updated)<<"\n期待出力との比較: "<<(passed?"一致":"不一致")<<"\n[個別テスト 7] "<<(passed?"合格":"不合格")<<'\n';
    if(!passed) return finish();++individual;
    // [統合テスト 1] DfD::_initAIFImage→DfD::_alternatingMinimization: 実初期化の出力をそのまま入力。
    Eigen::Tensor<double,4> images(2,1,1,2);images.setValues({{{{0,0}}},{{{255,255}}}});Eigen::VectorXd focuses(2);focuses<<1,2;
    DfD::FocalStack contrast(images,0.05,focuses,0.01,1);
    const auto initialized=DfD::_initAIFImage(contrast);Eigen::Tensor<double,3> average(1,1,2);average.setConstant(127.5);
    std::cout<<"\n統合入力準備コード: DfD::_initAIFImage(contrast);（先頭画像をそのまま渡す）\n";
    if(!run("統合テスト",1,"初期AIFからの実接続",initialized.first,contrast,average,16256.25)) return finish();++integration;
    return finish();
}
