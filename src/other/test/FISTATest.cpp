#include "depthFromDefocus.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {
// 入力準備として、各行をチャネル、各列を画素とするTensorを作る。
Eigen::Tensor<double,3> tensor(const Eigen::MatrixXd& m) {
    Eigen::Tensor<double,3> t(m.rows(),m.cols(),1);
    for(Eigen::Index c=0;c<m.rows();++c) for(Eigen::Index i=0;i<m.cols();++i) t(c,i,0)=m(c,i);
    return t;
}
void show(const char* name,const Eigen::Tensor<double,3>& t) {
    std::cout << name << " shape=(" << t.dimension(0) << ',' << t.dimension(1) << ',' << t.dimension(2) << ")\n";
    for(Eigen::Index c=0;c<t.dimension(0);++c) {Eigen::Tensor<double,2> m=t.chip(c,0);std::cout<<"C="<<c<<'\n'<<m<<'\n';}
}
bool same(const Eigen::Tensor<double,3>& a,const Eigen::Tensor<double,3>& b) {
    if(a.dimensions()!=b.dimensions()) return false;
    for(Eigen::Index i=0;i<a.size();++i) if(a.data()[i]!=b.data()[i]) return false;
    return true;
}
// 実関数を直接呼び、既知解・回数・型・値域・入力保持または例外を比較する。
bool run(const char* category,int number,const char* name,const Eigen::Tensor<double,3>& J,
         const Eigen::Tensor<double,3>& I,const Eigen::MatrixXd& A,double L,int times,double mag,
         const Eigen::Tensor<double,3>& expected,int expectedNext,const char* error=nullptr,int* returnedNext=nullptr) {
    const bool update=number==9 && std::string(category)=="個別テスト";
    std::cout << "\n[" << category << ' ' << number << "] " << name << "\n対象関数: " << (update?"DfD::_calcFISTAUpdate":"DfD::_FISTA")
              << "\n概要: " << name << '\n';show("入力 J",J);show(update?"入力 y":"入力 I",I);
    std::cout << "入力 A:\n" << A << "\n入力 L=" << L << "、iterationTimes=" << times << "、iterationMagnification=" << mag
              << "\n実行コード: " << (update?"get<0>(DfD::_calcFISTAUpdate(I,A,J,1/L));":"DfD::_FISTA(J,I,A,L,times,mag);")
              << "\n期待条件: 型・shape・有限・[0,255]・rtol=0,atol=1e-4・入力保持、または指定例外\n";
    if(error) std::cout << "期待出力: std::domain_error: " << error << '\n';
    else {show("期待出力 解",expected);if(!update) std::cout << "期待出力 次回回数: " << expectedNext << '\n';}
    const auto oldI=I,oldJ=J;const Eigen::MatrixXd oldA=A;bool passed=false;
    try {
        Eigen::Tensor<double,3> actual;
        int next=0;
        if(update) actual=std::get<0>(DfD::_calcFISTAUpdate(I,A,J,1.0/L));
        else {
            auto result=DfD::_FISTA(J,I,A,L,times,mag);
            static_assert(std::is_same_v<decltype(result),std::tuple<Eigen::Tensor<double,3>,int,double,Eigen::Tensor<double,3>>>);
            actual=std::move(std::get<0>(result));next=std::get<1>(result);
            const double finalT=std::get<2>(result);const auto& finalY=std::get<3>(result);
            std::cout << "実際の出力 t: " << finalT << '\n';show("実際の出力 y",finalY);
            if(!std::isfinite(finalT) || finalT<=0 || finalY.dimensions()!=I.dimensions()) return false;
            for(Eigen::Index i=0;i<finalY.size();++i) if(!std::isfinite(finalY.data()[i])) return false;
            if(times<=3) {
                const double ts[]={0,1.618033988749895,2.193527085331054,2.749791340120445};
                std::cout << "期待出力 t: " << ts[times] << '\n';
                if(std::abs(finalT-ts[times])>1e-4) return false;
            }
            if(std::string(category)=="個別テスト" && number==11) {
                const double v=times==1?0.5:times==2?0.9806575719219953:1.391962641502581;
                Eigen::MatrixXd expectedY(2,2);expectedY<<v,4,2*v,8;
                show("期待出力 y",tensor(expectedY));
                for(Eigen::Index c=0;c<2;++c) for(Eigen::Index i=0;i<2;++i)
                    if(std::abs(finalY(c,i,0)-expectedY(c,i))>1e-4) return false;
            }
            if(std::string(category)=="個別テスト" && number==12) {
                std::cout << "期待出力 y: 256.5451184115596\n";
                if(std::abs(finalY(0,0,0)-256.5451184115596)>1e-4) return false;
            }
            std::cout << "実際の出力 次回回数: " << next << '\n';
        }
        show("実際の出力 解",actual);
        passed=!error && (update || next==expectedNext) && actual.dimensions()==expected.dimensions()
            && actual.dimensions()==I.dimensions();
        if(passed) for(Eigen::Index i=0;i<actual.size();++i) passed=passed && std::isfinite(actual.data()[i])
            && actual.data()[i]>=0 && actual.data()[i]<=255 && std::abs(actual.data()[i]-expected.data()[i])<=1e-4;
        if(returnedNext && passed) *returnedNext=next;
    } catch(const std::domain_error& e) {
        std::cout << "実際の出力: std::domain_error: " << e.what() << '\n';passed=error && std::string(error)==e.what();
    } catch(const std::exception& e) {std::cout << "想定外例外: " << e.what() << '\n';}
    passed=passed && same(I,oldI) && same(J,oldJ) && A.rows()==oldA.rows() && A.cols()==oldA.cols()
        && (A.array()==oldA.array()).all();
    std::cout << "期待出力との比較: " << (passed?"一致":"不一致") << "\n[" << category << ' ' << number << "] " << (passed?"合格":"不合格") << '\n';
    return passed;
}
}
int main() {
    std::cout << std::setprecision(17);int individual=0,integration=0,abnormal=0;
    auto finish=[&]() {
        std::cout << "\n個別テスト: " << individual << "/12件合格\n統合テスト: " << integration << "/1件合格\n異常系テスト: "
                  << abnormal << "/4件合格\n全体: " << individual+integration+abnormal << "/17件合格\n";
        if(individual+integration+abnormal<17) std::cout << "最初の不合格で停止。後続は未実行。\n";
        return individual==12 && integration==1 && abnormal==4?0:1;
    };
    Eigen::MatrixXd A(4,2);A<<1,0,0,1,1,0,0,1;
    Eigen::MatrixXd j(2,4),i(2,2),e(2,2);j<<1,2,5,6,3,4,7,8;i<<9,10,11,12;e<<3,4,5,6;
    const auto J=tensor(j),I=tensor(i),mean=tensor(e);
    // [個別テスト 1] DfD::_FISTA: 3反復と次回4回。
    if(!run("個別テスト",1,"3回更新・次回4",J,I,A,4,3,1.5,mean,4)) return finish();++individual;
    // [個別テスト 2] DfD::_FISTA: 最小反復と切り捨て。
    if(!run("個別テスト",2,"1回更新・次回1",J,I,A,4,1,1.05,mean,1)) return finish();++individual;
    int next=0;
    // [個別テスト 3] DfD::_FISTA: 今回200回で、次回210回を返す。
    if(!run("個別テスト",3,"200→210",J,I,A,4,200,1.05,mean,210,nullptr,&next)) return finish();++individual;
    // [個別テスト 4] DfD::_FISTA: 前回の返却回数を実際に渡す。
    if(!run("個別テスト",4,"210→220",J,I,A,4,next,1.05,mean,220,nullptr,&next)) return finish();++individual;
    // [個別テスト 5] DfD::_FISTA: さらに返却回数を引き継ぐ。
    if(!run("個別テスト",5,"220→231",J,I,A,4,next,1.05,mean,231)) return finish();++individual;
    auto scalar=[](double v){return tensor(Eigen::MatrixXd::Constant(1,1,v));};
    // [個別テスト 6] DfD::_FISTA: 画素値の境界0と255。
    if(!run("個別テスト",6,"値域境界",scalar(255),scalar(0),Eigen::MatrixXd::Ones(1,1),2,1,1.5,scalar(255),1)) return finish();++individual;
    // [個別テスト 7] DfD::_FISTA: Lを再計算せずゼロAでも処理。
    if(!run("個別テスト",7,"ゼロカーネルと指定L",J,I,Eigen::MatrixXd::Zero(4,2),4,3,1.5,I,4)) return finish();++individual;
    // [個別テスト 8] DfD::_FISTA: 倍率が1より大きくても次回回数は同じでよい。
    if(!run("個別テスト",8,"倍率下側境界",J,I,A,4,3,std::nextafter(1.0,2.0),mean,3)) return finish();++individual;
    // [個別テスト 9] DfD::_calcFISTAUpdate: 実補助関数へ範囲外補助点を渡す。
    Eigen::MatrixXd outside(2,2);outside<<-10,300,20,40;
    if(!run("個別テスト",9,"範囲外補助点の実更新",tensor(Eigen::MatrixXd::Ones(2,2)),tensor(outside),Eigen::MatrixXd::Identity(2,2),2,1,1.5,tensor(Eigen::MatrixXd::Ones(2,2)),0)) return finish();++individual;
    // [個別テスト 10] DfD::_FISTA: 3チャネルでも共通の次回回数。
    j.resize(3,4);j<<1,2,3,4,5,6,7,8,9,10,11,12;i.resize(3,2);i<<9,10,11,12,13,14;e.resize(3,2);e<<2,3,6,7,10,11;
    if(!run("個別テスト",10,"3チャネル",tensor(j),tensor(i),A,4,3,1.5,tensor(e),4)) return finish();++individual;
    // [個別テスト 11] DfD::_FISTA: 1〜3反復の独立した固定解から非自明な加速を検証。
    Eigen::MatrixXd diagonal(2,2);diagonal<<1,0,0,2;j.resize(2,2);j<<2,8,4,16;
    for(int n=1;n<=3;++n) {
        const double v=n==1?0.5:n==2?0.875:1.2354931789414965;e.resize(2,2);e<<v,4,2*v,8;
        if(!run("個別テスト",11,"対角カーネルの加速",tensor(j),tensor(Eigen::MatrixXd::Zero(2,2)),diagonal,8,n,1.5,tensor(e),static_cast<int>(n*1.5))) return finish();
    }
    ++individual;
    // [個別テスト 12] DfD::_FISTA: 加速補助点が値域外となる入力の最終解を確認。
    if(!run("個別テスト",12,"加速と投影",scalar(255),scalar(0),Eigen::MatrixXd::Ones(1,1),4,5,1.5,scalar(255),7)) return finish();++individual;
    // [統合テスト 1] DfD::_FISTA: 実calcFISTAUpdateとの接続を既知解20で確認する。
    if(!run("統合テスト",1,"勾配更新との接続",scalar(20),scalar(10),Eigen::MatrixXd::Ones(1,1),2,3,1.5,scalar(20),4)) return finish();++integration;
    // [異常系テスト 1] DfD::_FISTA: 正の極小Lの逆数が非有限。
    if(!run("異常系テスト",1,"ステップサイズ異常",scalar(0),scalar(0),Eigen::MatrixXd::Ones(1,1),std::numeric_limits<double>::denorm_min(),1,1.5,scalar(0),0,"stepSizeは有限値である必要があります")) return finish();++abnormal;
    // [異常系テスト 2] DfD::_FISTA: 実補助関数で発生する勾配異常の伝播。
    if(!run("異常系テスト",2,"実勾配異常の伝播",scalar(0),scalar(1),Eigen::MatrixXd::Constant(1,1,1e200),1,1,1.5,scalar(0),0,"gradientの要素は有限値である必要があります")) return finish();++abnormal;
    // [異常系テスト 3] DfD::_FISTA: 有限な倍率でも回数積が非有限。
    if(!run("異常系テスト",3,"次回回数の非有限値",scalar(0),scalar(0),Eigen::MatrixXd::Ones(1,1),2,2,std::numeric_limits<double>::max(),scalar(0),0,"反復回数と倍率の積は有限値である必要があります")) return finish();++abnormal;
    // [異常系テスト 4] DfD::_FISTA: 有限な積でもint変換範囲を超える場合は拒否。
    if(!run("異常系テスト",4,"次回回数のint上限",scalar(0),scalar(0),Eigen::MatrixXd::Ones(1,1),2,1,2147483648.0,scalar(0),0,"反復回数と倍率の積は有限値である必要があります")) return finish();++abnormal;
    return finish();
}
