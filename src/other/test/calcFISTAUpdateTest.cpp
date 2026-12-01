#include "depthFromDefocus.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {
// 入力準備: 行列の各行をチャネル、各列を画素としてTensorへ格納する。
Eigen::Tensor<double,3> tensor(const Eigen::MatrixXd& m) {
    Eigen::Tensor<double,3> t(m.rows(),m.cols(),1);
    for(Eigen::Index c=0;c<m.rows();++c) for(Eigen::Index i=0;i<m.cols();++i) t(c,i,0)=m(c,i);
    return t;
}
bool same(const Eigen::Tensor<double,3>& a,const Eigen::Tensor<double,3>& b) {
    if(a.dimensions()!=b.dimensions()) return false;
    for(Eigen::Index i=0;i<a.size();++i) if(a.data()[i]!=b.data()[i]) return false;
    return true;
}
void show(const char* name,const Eigen::Tensor<double,3>& t) {
    std::cout << name << " shape=(" << t.dimension(0) << ',' << t.dimension(1) << ',' << t.dimension(2) << ")\n";
    for(Eigen::Index c=0;c<t.dimension(0);++c) {
        Eigen::Tensor<double,2> m=t.chip(c,0);std::cout << "C=" << c << '\n' << m << '\n';
    }
}
// 実関数を直接呼び、固定期待値または仕様の計算異常を比較する。
bool run(const char* category,int number,const char* name,const Eigen::Tensor<double,3>& y,
         const Eigen::MatrixXd& A,const Eigen::Tensor<double,3>& J,double step,
         const Eigen::Tensor<double,3>& expected,const char* error=nullptr) {
    std::cout << "\n[" << category << ' ' << number << "] " << name
              << "\n対象関数: DfD::_calcFISTAUpdate\n概要: " << name << '\n';
    show("入力 y",y);std::cout << "入力 A:\n" << A << '\n';show("入力 J",J);
    std::cout << "入力 stepSize=" << step << "\n実行コード: DfD::_calcFISTAUpdate(y,A,J,stepSize);\n"
              << "期待条件: Tensor型・shape保持・有限・[0,255]・rtol=0,atol=1e-4・全入力保持・独立メモリ、または指定例外\n";
    if(error) std::cout << "期待出力: std::domain_error: " << error << '\n';else show("期待出力 xNext",expected);
    const auto yBefore=y,JBefore=J;const Eigen::MatrixXd ABefore=A;
    bool passed=false;
    try {
        auto result=DfD::_calcFISTAUpdate(y,A,J,step);
        static_assert(std::is_same_v<decltype(result),std::tuple<Eigen::Tensor<double,3>,Eigen::VectorXd,Eigen::VectorXd,Eigen::VectorXd,Eigen::VectorXd,Eigen::VectorXd>>);
        auto& actual=std::get<0>(result);
        const auto& residual=std::get<3>(result);
        const auto& gradient=std::get<4>(result);
        const auto& candidate=std::get<5>(result);
        std::cout << "実際の出力 residual:\n" << residual << "\n実際の出力 gradient:\n" << gradient
                  << "\n実際の出力 candidate:\n" << candidate << '\n';
        const auto& yc=std::get<1>(result);const auto& jc=std::get<2>(result);
        Eigen::VectorXd expectedY(y.dimension(1)),expectedJ(J.dimension(1));
        for(Eigen::Index i=0;i<expectedY.size();++i) expectedY(i)=y(y.dimension(0)-1,i,0);
        for(Eigen::Index i=0;i<expectedJ.size();++i) expectedJ(i)=J(J.dimension(0)-1,i,0);
        std::cout << "期待出力 yc:\n" << expectedY << "\n期待出力 jc:\n" << expectedJ
                  << "\n実際の出力 yc:\n" << yc << "\n実際の出力 jc:\n" << jc << '\n';
        show("実際の出力 xNext",actual);
        passed=!error && yc.size()==expectedY.size() && jc.size()==expectedJ.size()
            && yc.allFinite() && jc.allFinite() && (yc.array()==expectedY.array()).all()
            && (jc.array()==expectedJ.array()).all() && residual.size()==A.rows() && gradient.size()==A.cols() && candidate.size()==A.cols()
            && residual.allFinite() && gradient.allFinite() && candidate.allFinite() && actual.dimensions()==expected.dimensions() && actual.dimensions()==y.dimensions()
            && actual.data()!=y.data() && actual.data()!=J.data() && actual.data()!=A.data();
        if(passed) for(Eigen::Index i=0;i<actual.size();++i)
            passed=passed && std::isfinite(actual.data()[i]) && actual.data()[i]>=0 && actual.data()[i]<=255
                && std::abs(actual.data()[i]-expected.data()[i])<=1e-4;
        // 個別6の最後のチャネルを固定期待値と比較し、出力順と実計算値を確認する。
        if(number==6 && std::string(category)=="個別テスト") {
            Eigen::VectorXd r(4),g(2),v(2);r<<1,-1,1,1;g<<8,2;v<<1,3.5;
            std::cout << "期待出力 residual:\n" << r << "\n期待出力 gradient:\n" << g
                      << "\n期待出力 candidate:\n" << v << '\n';
            passed=passed && (residual-r).cwiseAbs().maxCoeff()<=1e-4
                && (gradient-g).cwiseAbs().maxCoeff()<=1e-4 && (candidate-v).cwiseAbs().maxCoeff()<=1e-4;
        }
        // クリッピング前の候補を返していることを、範囲外の固定値でも確認する。
        if(std::string(category)=="個別テスト" && (number==3 || number==4)) {
            const double r=number==3?-200:100,g=number==3?-400:200,v=number==3?400:-100;
            std::cout << "期待出力 residual: " << r << "、gradient: " << g << "、candidate: " << v << '\n';
            passed=passed && std::abs(residual(0)-r)<=1e-4 && std::abs(gradient(0)-g)<=1e-4
                && std::abs(candidate(0)-v)<=1e-4;
        }
        // 出力を書き換えても入力に影響しないことを確認する。
        actual.setConstant(123);std::get<1>(result).setZero();std::get<2>(result).setZero();
    } catch(const std::domain_error& e) {
        std::cout << "実際の出力: std::domain_error: " << e.what() << '\n';
        passed=error && std::string(error)==e.what();
    } catch(const std::exception& e) {std::cout << "想定外の例外: " << e.what() << '\n';}
    passed=passed && same(y,yBefore) && same(J,JBefore) && A.rows()==ABefore.rows() && A.cols()==ABefore.cols()
        && (A.array()==ABefore.array()).all();
    std::cout << "期待出力との比較: " << (passed?"一致":"不一致") << "\n[" << category << ' ' << number
              << "] " << (passed?"合格":"不合格") << '\n';return passed;
}
}
int main() {
    std::cout << std::setprecision(17);int individual=0,abnormal=0;
    auto finish=[&]() {
        std::cout << "\n個別テスト: " << individual << "/10件合格\n統合テスト: 0/0件（C++親画像最適化未実装、1件未検証。FISTA接続はFISTATest.cppで確認）\n異常系テスト: "
                  << abnormal << "/3件合格\n全体: " << individual+abnormal << "/13件合格\n";
        if(individual+abnormal<13) std::cout << "最初の不合格で停止。後続ケース未実行。\n";
        return individual==10 && abnormal==3?0:1;
    };
    auto scalar=[](double x){return tensor(Eigen::MatrixXd::Constant(1,1,x));};
    Eigen::MatrixXd A=Eigen::MatrixXd::Ones(1,1);
    // [個別テスト 1] DfD::_calcFISTAUpdate: 単位カーネルの既知勾配ステップ。
    if(!run("個別テスト",1,"既知更新20",scalar(10),A,scalar(20),0.5,scalar(20))) return finish();++individual;
    // [個別テスト 2] DfD::_calcFISTAUpdate: 負の補助点を許容。
    if(!run("個別テスト",2,"負の補助点",scalar(-10),A,scalar(0),0.5,scalar(0))) return finish();++individual;
    // [個別テスト 3] DfD::_calcFISTAUpdate: 候補400を255へ投影。
    if(!run("個別テスト",3,"上限クリッピング",scalar(0),A,scalar(200),1,scalar(255))) return finish();++individual;
    // [個別テスト 4] DfD::_calcFISTAUpdate: 候補-100を0へ投影。
    if(!run("個別テスト",4,"下限クリッピング",scalar(100),A,scalar(0),1,scalar(0))) return finish();++individual;
    Eigen::MatrixXd y(2,1),J(2,1),e(2,1);y<<10,30;J<<20,40;e<<20,40;
    // [個別テスト 5] DfD::_calcFISTAUpdate: チャネルごとに独立した値を返す。
    if(!run("個別テスト",5,"チャネルの独立性",tensor(y),A,tensor(J),0.5,tensor(e))) return finish();++individual;
    Eigen::MatrixXd rect(4,2);rect<<1,0,0,1,1,1,2,1;
    y.resize(2,2);y<<1,2,3,4;J.resize(2,4);J<<2,1,4,5,2,5,6,9;e.resize(2,2);e<<3,2.5,1,3.5;
    // [個別テスト 6] DfD::_calcFISTAUpdate: 非正方形の既知残差・勾配から固定候補を比較。
    if(!run("個別テスト",6,"4行2列の既知更新",tensor(y),rect,tensor(J),0.25,tensor(e))) return finish();++individual;
    // [個別テスト 7] DfD::_calcFISTAUpdate: Tensorのチャネルと画素の軸対応を確認。
    y.resize(3,2);y<<1,2,3,4,5,6;J.resize(3,2);J<<7,8,9,10,11,12;
    if(!run("個別テスト",7,"3チャネル2画素",tensor(y),Eigen::MatrixXd::Identity(2,2),tensor(J),0.5,tensor(J))) return finish();++individual;
    // [個別テスト 8] DfD::_calcFISTAUpdate: ゼロ行列では範囲外補助点をそのまま投影。
    y.resize(1,2);y<<-10,300;e.resize(1,2);e<<0,255;
    if(!run("個別テスト",8,"ゼロカーネル",tensor(y),Eigen::MatrixXd::Zero(2,2),tensor(Eigen::MatrixXd::Zero(1,2)),1,tensor(e))) return finish();++individual;
    // [個別テスト 9] DfD::_calcFISTAUpdate: 正の極小ステップ。
    if(!run("個別テスト",9,"極小ステップ",scalar(10),A,scalar(20),1e-300,scalar(10))) return finish();++individual;
    // [個別テスト 10] DfD::_calcFISTAUpdate: カーネル値256も通常計算する。
    if(!run("個別テスト",10,"カーネル256",scalar(0),Eigen::MatrixXd::Constant(1,1,256),scalar(1),0.001,scalar(0.512))) return finish();++individual;
    // [異常系テスト 1] DfD::_calcFISTAUpdate: 有限入力から残差がオーバーフロー。
    if(!run("異常系テスト",1,"残差の非有限値",scalar(1e200),Eigen::MatrixXd::Constant(1,1,1e200),scalar(0),0.5,scalar(0),"residualの要素は有限値である必要があります")) return finish();++abnormal;
    // [異常系テスト 2] DfD::_calcFISTAUpdate: 有限残差から勾配がオーバーフロー。
    if(!run("異常系テスト",2,"勾配の非有限値",scalar(1e100),Eigen::MatrixXd::Constant(1,1,1e200),scalar(0),0.5,scalar(0),"gradientの要素は有限値である必要があります")) return finish();++abnormal;
    // [異常系テスト 3] DfD::_calcFISTAUpdate: 候補の無限大をクリッピングで隠さない。
    if(!run("異常系テスト",3,"候補の非有限値",scalar(10),A,scalar(0),1e308,scalar(0),"candidateの要素は有限値である必要があります")) return finish();++abnormal;
    return finish();
}
