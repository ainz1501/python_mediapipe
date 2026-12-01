#include "depthFromDefocus.hpp"
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {
// 実関数へ直接入力し、固定期待値または計算異常の例外と入力保持を比較する。
bool run(const char* category,int number,const char* name,const Eigen::MatrixXd& A,
         int times,double expected,const char* error=nullptr) {
    std::cout << "\n[" << category << ' ' << number << "] " << name
              << "\n対象関数: DfD::_calcLipschitz\n概要: " << name << "\n入力 gaussianFullKernel(" << A.rows() << ',' << A.cols()
              << "):\n" << A << "\n入力 powerIterationTimes: " << times
              << "\n実行コード: DfD::_calcLipschitz(A,times);\n期待条件: 有限double、rtol=0・atol=1e-4、全入力保持、または指定例外\n";
    if(error) std::cout << "期待出力: std::domain_error: " << error << '\n';
    else std::cout << "期待出力 L: " << expected << '\n';
    const Eigen::MatrixXd before=A;bool passed=false;
    try {
        const auto result=DfD::_calcLipschitz(A,times);
        static_assert(std::is_same_v<std::remove_cv_t<decltype(result)>,std::tuple<double,Eigen::MatrixXd,Eigen::VectorXd,double>>);
        const auto& [actual,gramMatrix,w,wNorm]=result;
        std::cout << "実際の出力 gramMatrix:\n" << gramMatrix << "\n実際の出力 w:\n" << w
                  << "\n実際の出力 wNorm: " << wNorm << '\n';
        std::cout << "実際の出力 L: " << actual << '\n';
        passed=!error && gramMatrix.rows()==A.cols() && gramMatrix.cols()==A.cols()
            && w.size()==A.cols() && gramMatrix.allFinite() && w.allFinite() && std::isfinite(wNorm) && wNorm>0 && std::isfinite(actual) && actual>0 && std::abs(actual-expected)<=1e-4;
        // 個別9は表示入力と同じ固定Gram・最終w・ノルムを比較する。
        if(number==9 && std::string(category)=="個別テスト") {
            Eigen::MatrixXd g(2,2);g<<6,3,3,3;Eigen::VectorXd v(2);v<<4.5,3;
            const double n=5.408326913195984;
            std::cout << "期待出力 gramMatrix:\n" << g << "\n期待出力 w:\n" << v << "\n期待出力 wNorm: " << n << '\n';
            passed=passed && (gramMatrix-g).cwiseAbs().maxCoeff()<=1e-4 && (w-v).cwiseAbs().maxCoeff()<=1e-4 && std::abs(wNorm-n)<=1e-4;
        }
    } catch(const std::domain_error& e) {
        std::cout << "実際の出力: std::domain_error: " << e.what() << '\n';
        passed=error && std::string(error)==e.what();
    } catch(const std::exception& e) {std::cout << "想定外の例外: " << e.what() << '\n';}
    passed=passed && A.rows()==before.rows() && A.cols()==before.cols() && (A.array()==before.array()).all();
    std::cout << "期待出力との比較: " << (passed?"一致":"不一致") << "\n[" << category << ' ' << number
              << "] " << (passed?"合格":"不合格") << '\n';return passed;
}
}
int main() {
    std::cout << std::setprecision(17);int individual=0,abnormal=0;
    auto finish=[&]() {
        std::cout << "\n個別テスト: " << individual << "/9件合格\n統合テスト: 0/0件（親接続はoptimizeAIFImageTest.cppで確認）\n異常系テスト: "
                  << abnormal << "/4件合格\n全体: " << individual+abnormal << "/13件合格\n";
        if(individual+abnormal<13) std::cout << "最初の不合格で停止。後続は未実行。\n";
        return individual==9 && abnormal==4?0:1;
    };
    // [個別テスト 1] DfD::_calcLipschitz: 単位行列の最大固有値1からL=2。
    if(!run("個別テスト",1,"単位行列",Eigen::MatrixXd::Identity(2,2),100,2)) return finish();++individual;
    // [個別テスト 2] DfD::_calcLipschitz: 2枚の単位行列を縦に並べる。
    Eigen::MatrixXd stacked(4,2);stacked<<1,0,0,1,1,0,0,1;
    if(!run("個別テスト",2,"2画像の単位行列",stacked,100,4)) return finish();++individual;
    // [個別テスト 3] DfD::_calcLipschitz: 最小行列・最小反復数。
    if(!run("個別テスト",3,"1画素1反復",Eigen::MatrixXd::Ones(1,1),1,2)) return finish();++individual;
    // [個別テスト 4] DfD::_calcLipschitz: A=3の平方と係数2。
    if(!run("個別テスト",4,"1画素の倍率3",Eigen::MatrixXd::Constant(1,1,3),1,18)) return finish();++individual;
    Eigen::MatrixXd diagonal(2,2);diagonal<<2,0,0,1;
    // [個別テスト 5] DfD::_calcLipschitz: 指定1反復のレイリー商。
    if(!run("個別テスト",5,"対角行列1反復",diagonal,1,130.0/17)) return finish();++individual;
    // [個別テスト 6] DfD::_calcLipschitz: 指定2反復で値が変わる。
    if(!run("個別テスト",6,"対角行列2反復",diagonal,2,2050.0/257)) return finish();++individual;
    // [個別テスト 7] DfD::_calcLipschitz: 十分な反復でL=8に近づく。
    if(!run("個別テスト",7,"対角行列100反復",diagonal,100,8)) return finish();++individual;
    // [個別テスト 8] DfD::_calcLipschitz: 非対角行列の独立した既知固有値。
    Eigen::MatrixXd triangular(2,2);triangular<<1,2,0,1;
    if(!run("個別テスト",8,"非対角行列",triangular,100,11.65685424949238)) return finish();++individual;
    // [個別テスト 9] DfD::_calcLipschitz: 4出力を独立した既知値と比較。
    Eigen::MatrixXd sample(4,2);sample<<1,0,0,1,1,1,2,1;
    if(!run("個別テスト",9,"Gram・最終ベクトル・ノルム",sample,1,204.0/13)) return finish();++individual;
    // [異常系テスト 1] DfD::_calcLipschitz: ゼロノルムで0除算しない。
    if(!run("異常系テスト",1,"ゼロ行列",Eigen::MatrixXd::Zero(1,1),100,0,"wNormは0より大きい必要があります")) return finish();++abnormal;
    // [異常系テスト 2] DfD::_calcLipschitz: 有限入力からGramが非有限になる。
    if(!run("異常系テスト",2,"Gramの非有限値",Eigen::MatrixXd::Constant(1,1,1e200),100,0,"gramMatrixの要素は有限値である必要があります")) return finish();++abnormal;
    // [異常系テスト 3] DfD::_calcLipschitz: 有限Gramでもノルムの二乗和がオーバーフロー。
    if(!run("異常系テスト",3,"ノルムの非有限値",Eigen::MatrixXd::Constant(1,1,1e100),100,0,"wNormは有限値である必要があります")) return finish();++abnormal;
    // [異常系テスト 4] DfD::_calcLipschitz: 極小入力で数値上ゼロになる場合も拒否。
    if(!run("異常系テスト",4,"極小値のゼロノルム",Eigen::MatrixXd::Constant(1,1,1e-200),100,0,"wNormは0より大きい必要があります")) return finish();++abnormal;
    return finish();
}
