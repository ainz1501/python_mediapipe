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
bool run(const char* category,int number,const char* name,const Eigen::MatrixXd& A,const DfD::FocalStack& s,
         const Eigen::Tensor<double,3>& input,int times,const Eigen::Tensor<double,3>& expected,int expectedNext,
         const char* error=nullptr) {
    const bool directL=std::string(category)=="個別テスト" && number==5;
    const bool directF=std::string(category)=="個別テスト" && number==6;
    const char* target=directL?"DfD::_calcLipschitz":directF?"DfD::_FISTA":"DfD::_optimizeAIFImage";
    std::cout<<"\n["<<category<<' '<<number<<"] "<<name<<"\n対象関数: "<<target<<"\n概要: "<<name<<"\n入力 gaussianFullKernel:\n"<<A<<'\n';
    show("入力 AIFImage",input);
    for(Eigen::Index k=0;k<s.img.dimension(0);++k) {Eigen::Tensor<double,3> t=s.img.chip(k,0);std::cout<<"入力焦点画像 K="<<k<<'\n';show("img",t);}
    std::cout<<"入力 allImg:\n"<<s.allImg<<"\n入力焦点距離="<<s.focalLength<<"、開口径="<<s.apertureDiameter<<"、画素幅="<<s.pixelSize
             <<"\n入力合焦距離:\n"<<s.focusDistance<<"\n入力 imageHeight="<<s.imageHeight<<"、imageWidth="<<s.imageWidth
             <<"\n今回反復回数="<<times<<"、べき乗法回数="<<DfD::DfDDefaults::powerIterationTimes
             <<"、倍率="<<DfD::DfDDefaults::fistaIterationMagnification
             <<"\n実行コード: "<<(directL?"get<0>(DfD::_calcLipschitz(A,100));":directF?"DfD::_FISTA(J,I,A,4,times,1.05);":"DfD::_optimizeAIFImage(A,stack,input,times);")
             <<"\n期待条件: 型・shape・有限・値域・全入力保持、数値rtol=0,atol=1e-4、または指定例外\n";
    if(error) std::cout<<"期待出力: std::domain_error: "<<error<<'\n';
    else if(directL) std::cout<<"期待出力 L: 4\n";
    else {show("期待出力画像",expected);std::cout<<"期待出力 次回回数: "<<expectedNext<<'\n';}
    const auto before=input;const DfD::FocalStack original=s;const Eigen::MatrixXd oldA=A;bool passed=false;
    try {
        if(directL) {
            const double L=std::get<0>(DfD::_calcLipschitz(A,100));std::cout<<"実際の出力 L: "<<L<<'\n';passed=std::isfinite(L)&&std::abs(L-4)<=1e-4;
        } else {
            std::pair<Eigen::Tensor<double,3>,int> actual;
            if(directF) {
                const Eigen::Index C=input.dimension(0),H=input.dimension(1),W=input.dimension(2);
                Eigen::Tensor<double,3> J(C,s.allImg.cols(),1),I(C,H*W,1);
                for(Eigen::Index c=0;c<C;++c) {
                    for(Eigen::Index i=0;i<s.allImg.cols();++i) J(c,i,0)=s.allImg(c,i);
                    for(Eigen::Index y=0;y<H;++y) for(Eigen::Index x=0;x<W;++x) I(c,y*W+x,0)=input(c,y,x);
                }
                show("入力 J",J);show("入力 I",I);std::cout<<"入力 L=4、倍率=1.05\n";
                const auto result=DfD::_FISTA(J,I,A,4,times,1.05);
                actual.first.resize(C,H,W);actual.second=std::get<1>(result);
                for(Eigen::Index c=0;c<C;++c) for(Eigen::Index y=0;y<H;++y) for(Eigen::Index x=0;x<W;++x) actual.first(c,y,x)=std::get<0>(result)(c,y*W+x,0);
            } else {
                auto result=DfD::_optimizeAIFImage(A,s,input,times);
                static_assert(std::is_same_v<decltype(result),std::tuple<Eigen::Tensor<double,3>,int,Eigen::Tensor<double,3>,Eigen::Tensor<double,3>,Eigen::Tensor<double,3>>>);
                const auto& outJ=std::get<2>(result);const auto& outI=std::get<3>(result);const auto& updatedI=std::get<4>(result);
                const Eigen::Index C=input.dimension(0),H=input.dimension(1),W=input.dimension(2);
                Eigen::Tensor<double,3> expectedJ(C,s.allImg.cols(),1),expectedI(C,H*W,1),expectedUpdated(C,H*W,1);
                for(Eigen::Index c=0;c<C;++c) {
                    for(Eigen::Index i=0;i<s.allImg.cols();++i) expectedJ(c,i,0)=s.allImg(c,i);
                    for(Eigen::Index y=0;y<H;++y) for(Eigen::Index x=0;x<W;++x) {
                        expectedI(c,y*W+x,0)=input(c,y,x);expectedUpdated(c,y*W+x,0)=expected(c,y,x);
                    }
                }
                show("期待出力 J",expectedJ);show("実際の出力 J",outJ);
                show("期待出力 I",expectedI);show("実際の出力 I",outI);
                show("期待出力 result(0)",expectedUpdated);show("実際の出力 result(0)",updatedI);
                if(!equal(outJ,expectedJ) || !equal(outI,expectedI) || updatedI.dimensions()!=expectedUpdated.dimensions()) {
                    std::cout<<"追加出力の比較: 不一致・不合格\n";return false;
                }
                for(Eigen::Index i=0;i<updatedI.size();++i) if(!std::isfinite(updatedI.data()[i])
                    || std::abs(updatedI.data()[i]-expectedUpdated.data()[i])>1e-4) {
                    std::cout<<"更新列ベクトルの比較: 不一致・不合格\n";return false;
                }
                actual.first=std::move(std::get<0>(result));actual.second=std::get<1>(result);
                // 追加出力の変更が入力へ影響しないことを確認する。
                std::get<2>(result).setZero();std::get<3>(result).setZero();std::get<4>(result).setZero();
            }
            show("実際の出力画像",actual.first);std::cout<<"実際の出力 次回回数: "<<actual.second<<'\n';
            passed=!error && actual.first.dimensions()==expected.dimensions() && actual.first.dimensions()==input.dimensions() && actual.second==expectedNext;
            if(passed) for(Eigen::Index i=0;i<actual.first.size();++i) passed=passed && std::isfinite(actual.first.data()[i])
                && actual.first.data()[i]>=0 && actual.first.data()[i]<=255 && std::abs(actual.first.data()[i]-expected.data()[i])<=1e-4;
        }
    } catch(const std::domain_error& e) {std::cout<<"実際の出力: std::domain_error: "<<e.what()<<'\n';passed=error && std::string(error)==e.what();}
    catch(const std::exception& e) {std::cout<<"想定外例外: "<<e.what()<<'\n';}
    passed=passed && equal(input,before) && A.rows()==oldA.rows() && A.cols()==oldA.cols() && (A.array()==oldA.array()).all()
        && s.img.dimensions()==original.img.dimensions() && s.allImg.rows()==original.allImg.rows() && s.allImg.cols()==original.allImg.cols()
        && (s.allImg.array()==original.allImg.array()).all() && s.focusDistance.size()==original.focusDistance.size()
        && (s.focusDistance.array()==original.focusDistance.array()).all() && s.focalLength==original.focalLength
        && s.apertureDiameter==original.apertureDiameter && s.pixelSize==original.pixelSize && s.imageHeight==original.imageHeight && s.imageWidth==original.imageWidth;
    for(Eigen::Index i=0;i<s.img.size();++i) passed=passed && s.img.data()[i]==original.img.data()[i];
    std::cout<<"期待出力との比較: "<<(passed?"一致":"不一致")<<"\n["<<category<<' '<<number<<"] "<<(passed?"合格":"不合格")<<'\n';return passed;
}
}
int main() {
    std::cout<<std::setprecision(17);int individual=0,integration=0,abnormal=0;
    auto finish=[&]() {
        std::cout<<"\n個別テスト: "<<individual<<"/7件合格\n統合テスト: "<<integration<<"/2件合格\n異常系テスト: "<<abnormal<<"/3件合格\n全体: "<<individual+integration+abnormal<<"/12件合格\n";
        if(individual+integration+abnormal<12) std::cout<<"最初の不合格で停止。後続ケース未実行。\n";
        return individual==7&&integration==2&&abnormal==3?0:1;
    };
    Eigen::MatrixXd A(4,2);A<<1,0,0,1,1,0,0,1;
    DfD::FocalStack base=stack(2,2,1,2);auto input=image(2,1,2,9),mean=image(2,1,2,3);
    // [個別テスト 1] DfD::_optimizeAIFImage: 横長・2画像・2チャネルの平均画像。
    if(!run("個別テスト",1,"横長の画像復元",A,base,input,200,mean,210)) return finish();++individual;
    // [個別テスト 2] DfD::_optimizeAIFImage: 縦長で画素軸を取り違えない。
    if(!run("個別テスト",2,"縦長の画像復元",A,stack(2,2,2,1),image(2,2,1,9),200,image(2,2,1,3),210)) return finish();++individual;
    // [個別テスト 3] DfD::_optimizeAIFImage: 2次元空間構造を復元する。
    DfD::FocalStack square=stack(1,1,2,2);
    if(!run("個別テスト",3,"2行2列の画像",Eigen::MatrixXd::Identity(4,4),square,image(1,2,2,9),200,image(1,2,2,1),210)) return finish();++individual;
    // [個別テスト 4] DfD::_optimizeAIFImage: 全要素0・255のチャネル境界。
    Eigen::Tensor<double,4> extremes(1,2,1,2);extremes.setValues({{{{0,0}},{{255,255}}}});Eigen::VectorXd focus(1);focus<<1;
    DfD::FocalStack boundary(extremes,0.05,focus,0.01,1);Eigen::Tensor<double,3> expected=extremes.chip(0,0);
    if(!run("個別テスト",4,"画像値域境界",Eigen::MatrixXd::Identity(2,2),boundary,input,200,expected,210)) return finish();++individual;
    // [個別テスト 5] DfD::_calcLipschitz: 実計算L=4を直接確認。
    if(!run("個別テスト",5,"実Lの既知値",A,base,input,200,mean,210)) return finish();++individual;
    // [個別テスト 6] DfD::_FISTA: 実更新解と次回回数を直接確認。
    if(!run("個別テスト",6,"実FISTAの既知値",A,base,input,200,mean,210)) return finish();++individual;
    // [個別テスト 7] DfD::_optimizeAIFImage: 255超のカーネルを画像上限へクリッピングしない。
    Eigen::Tensor<double,3> zero(2,1,2);zero.setZero();expected.resize(2,1,2);expected.setValues({{{7.0/1024,7.0/1024}},{{11.0/1024,11.0/1024}}});
    if(!run("個別テスト",7,"カーネル256の対称解",Eigen::MatrixXd::Constant(4,2,256),base,zero,200,expected,210)) return finish();++individual;
    // [統合テスト 1] DfD::_optimizeAIFImage: 今回3回をそのまま実FISTAへ渡す。
    if(!run("統合テスト",1,"L計算・実更新・画像復元",A,base,input,3,mean,3)) return finish();++integration;
    // [統合テスト 2] DfD::_optimizeAIFImage: 実カーネル生成結果を入力する。
    Eigen::MatrixXd depth=Eigen::MatrixXd::Ones(1,2);const Eigen::MatrixXd generated=DfD::_makeGaussianFullKernel(depth,base);
    std::cout<<"\n統合2の入力準備: DfD::_makeGaussianFullKernel(depth,base);\n入力 depth:\n"<<depth<<'\n';
    if(!run("統合テスト",2,"実カーネルからの画像更新",generated,base,input,3,mean,3)) return finish();++integration;
    // [異常系テスト 1] DfD::_optimizeAIFImage: ゼロカーネルの例外を伝播。
    if(!run("異常系テスト",1,"ゼロカーネル",Eigen::MatrixXd::Zero(4,2),base,input,3,mean,3,"wNormは0より大きい必要があります")) return finish();++abnormal;
    // [異常系テスト 2] DfD::_optimizeAIFImage: Gram非有限の例外を伝播。
    if(!run("異常系テスト",2,"Gramオーバーフロー",Eigen::MatrixXd::Constant(4,2,1e200),base,input,3,mean,3,"gramMatrixの要素は有限値である必要があります")) return finish();++abnormal;
    // [異常系テスト 3] DfD::_optimizeAIFImage: ノルム非有限の例外を伝播。
    if(!run("異常系テスト",3,"ノルムオーバーフロー",Eigen::MatrixXd::Constant(4,2,1e100),base,input,3,mean,3,"wNormは有限値である必要があります")) return finish();++abnormal;
    return finish();
}
