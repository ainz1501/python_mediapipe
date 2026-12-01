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
// 実関数へ直接入力し、既知画像または不変条件と全入力保持を検証する。
bool run(const char* category,int number,const char* name,const DfD::FocalStack& s,
         const Eigen::Tensor<double,3>* expected,int mode=0) {
    const char* target=mode==1?"DfD::_initAIFImage":mode==2?"DfD::_alternatingMinimization":"DfD::depthFromDefocus";
    const Eigen::Index C=s.img.dimension(1),H=s.img.dimension(2),W=s.img.dimension(3);
    std::cout<<"\n["<<category<<' '<<number<<"] "<<name<<"\n対象関数: "<<target<<"\n概要: "<<name<<'\n';
    for(Eigen::Index k=0;k<s.img.dimension(0);++k) {Eigen::Tensor<double,3> t=s.img.chip(k,0);std::cout<<"入力焦点画像 K="<<k<<'\n';show("img",t);}
    std::cout<<"入力 allImg:\n"<<s.allImg<<"\n入力焦点距離="<<s.focalLength<<"、開口径="<<s.apertureDiameter<<"、画素幅="<<s.pixelSize
             <<"\n入力合焦距離:\n"<<s.focusDistance<<"\n入力 imageHeight="<<s.imageHeight<<"、imageWidth="<<s.imageWidth
             <<"\n実行コード: "<<(mode==1?"DfD::_initAIFImage(stack);":mode==2?"DfD::_alternatingMinimization(get<0>(DfD::_initAIFImage(stack)),stack);":"DfD::depthFromDefocus(stack);")
             <<"\n期待条件: 型・shape・有限性・画像値域[0,255]・深度範囲[0.1,10]・全入力保持、既知画像rtol=0,atol=1e-4\n";
    if(expected) show("期待出力 AIF画像",*expected);
    else std::cout<<"期待出力 AIF画像: Tensor(3,2,2)、全要素有限・[0,255]（真値未確定のため不変条件で比較）\n";
    if(mode!=1) std::cout<<"期待出力 深度: MatrixXd("<<H<<','<<W<<")、全要素有限・[0.1,10]\n";
    const DfD::FocalStack before=s;
    Eigen::MatrixXd depth;Eigen::Tensor<double,3> actual;
    if(mode==1) {
        const auto result=DfD::_initAIFImage(s);
        static_assert(std::is_same_v<std::remove_cv_t<decltype(result)>,std::pair<Eigen::Tensor<double,3>,Eigen::MatrixXi>>);
        actual=result.first;
    } else if(mode==2) {
        const auto initial=DfD::_initAIFImage(s);show("入力 initialAIFImage",initial.first);
        const auto result=DfD::_alternatingMinimization(initial.first,s);depth=std::get<0>(result);actual=std::get<1>(result);
    } else {
        const auto result=DfD::depthFromDefocus(s);
        static_assert(std::is_same_v<std::remove_cv_t<decltype(result)>,std::pair<Eigen::MatrixXd,Eigen::Tensor<double,3>>>);
        depth=result.first;actual=result.second;
    }
    if(mode!=1) std::cout<<"実際の出力 depthMap:\n"<<depth<<'\n';show("実際の出力 AIF画像",actual);
    bool passed=actual.dimension(0)==C && actual.dimension(1)==H && actual.dimension(2)==W;
    if(mode!=1) passed=passed && depth.rows()==H && depth.cols()==W && depth.allFinite() && (depth.array()>=0.1).all() && (depth.array()<=10).all();
    if(expected) passed=passed && actual.dimensions()==expected->dimensions();
    if(passed) for(Eigen::Index i=0;i<actual.size();++i) {
        passed=passed && std::isfinite(actual.data()[i]) && actual.data()[i]>=0 && actual.data()[i]<=255;
        if(expected) passed=passed && std::abs(actual.data()[i]-expected->data()[i])<=1e-4;
    }
    // 全画像・光学属性・連結行列の値とshapeを比較し、入力保持を確認する。
    passed=passed && s.img.dimensions()==before.img.dimensions() && s.allImg.rows()==before.allImg.rows() && s.allImg.cols()==before.allImg.cols()
        && (s.allImg.array()==before.allImg.array()).all() && s.focusDistance.size()==before.focusDistance.size()
        && (s.focusDistance.array()==before.focusDistance.array()).all() && s.focalLength==before.focalLength
        && s.apertureDiameter==before.apertureDiameter && s.pixelSize==before.pixelSize && s.imageHeight==before.imageHeight && s.imageWidth==before.imageWidth;
    for(Eigen::Index i=0;i<s.img.size();++i) passed=passed && s.img.data()[i]==before.img.data()[i];
    std::cout<<"期待出力との比較: "<<(passed?"一致":"不一致")<<"\n["<<category<<' '<<number<<"] "<<(passed?"合格":"不合格")<<'\n';return passed;
}
}
int main() {
    std::cout<<std::setprecision(17);int individual=0,integration=0;
    auto finish=[&]() {
        std::cout<<"\n個別テスト: "<<individual<<"/2件合格\n統合テスト: "<<integration<<"/6件合格\n異常系テスト: 0/0件（入力チェック省略）\n全体: "<<individual+integration<<"/8件合格\n";
        if(individual+integration<8) std::cout<<"最初の不合格で停止。後続ケース未実行。\n";
        return individual==2&&integration==6?0:1;
    };
    DfD::FocalStack single=stack(1,3,2,2);auto singleImage=image(3,2,2,1);
    // [個別テスト 1] DfD::_initAIFImage: 実初期画像の3チャネル2×2契約。
    if(!run("個別テスト",1,"単一画像の実初期化",single,&singleImage,1)) return finish();++individual;
    // [個別テスト 2] DfD::_alternatingMinimization: 実初期化と実最適化を直接接続。
    if(!run("個別テスト",2,"実交互最適化の出力契約",single,&singleImage,2)) return finish();++individual;
    // [統合テスト 1] DfD::depthFromDefocus: 単一画像なら入力画像を復元。
    if(!run("統合テスト",1,"3チャネル2×2の全処理",single,&singleImage)) return finish();++integration;
    // [統合テスト 2] DfD::depthFromDefocus: 複数チャネルの横長画像を既知平均と比較。
    auto mean=image(2,1,2,3);
    if(!run("統合テスト",2,"2画像2チャネルの横長平均",stack(2,2,1,2),&mean)) return finish();++integration;
    // [統合テスト 3] DfD::depthFromDefocus: 縦長でも同じ画素対応を保持。
    auto vertical=image(2,2,1,3);
    if(!run("統合テスト",3,"縦長のチャネル分離",stack(2,2,2,1),&vertical)) return finish();++integration;
    // [統合テスト 4] DfD::depthFromDefocus: 0/255の2画像の既知平均127.5。
    Eigen::Tensor<double,4> contrast(2,1,1,2);contrast.setValues({{{{0,0}}},{{{255,255}}}});Eigen::VectorXd focus(2);focus<<1,2;
    DfD::FocalStack extremes(contrast,0.05,focus,0.01,1);Eigen::Tensor<double,3> gray(1,1,2);gray.setConstant(127.5);
    if(!run("統合テスト",4,"0と255の平均画像",extremes,&gray)) return finish();++integration;
    // [統合テスト 5] DfD::depthFromDefocus: ゼロ1画素の非空返却。
    Eigen::Tensor<double,4> zero(1,1,1,1);zero.setZero();Eigen::VectorXd oneFocus(1);oneFocus<<1;
    DfD::FocalStack zeros(zero,0.05,oneFocus,0.01,1);Eigen::Tensor<double,3> zeroImage=zero.chip(0,0);
    if(!run("統合テスト",5,"ゼロ1画素",zeros,&zeroImage)) return finish();++integration;
    // [統合テスト 6] DfD::depthFromDefocus: 非自明ぼけ入力の未知解は不変条件で検証。
    DfD::FocalStack sampled=stack(2,3,2,2);DfD::FocalStack blurred(sampled.img,0.05,focus,0.01,5e-6);
    if(!run("統合テスト",6,"非自明ぼけの3チャネル2×2",blurred,nullptr)) return finish();++integration;
    return finish();
}
