#include "depthFromDefocus.hpp"
#include <opencv2/core/utility.hpp>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <set>
#include <thread>
#include <string>
#include <vector>
#include <algorithm>

namespace {
using Result = std::tuple<Eigen::MatrixXd,double,double,double,Eigen::MatrixXd>;
// 全5出力を保存した実逐次版のファイルと比較する。アルゴリズムの再実装は行わない。
void writeResult(std::ostream& out, const Result& result) {
    out << std::setprecision(17) << std::get<0>(result).rows() << ' ' << std::get<0>(result).cols() << '\n';
    for (Eigen::Index i=0;i<std::get<0>(result).size();++i) out << std::get<0>(result).data()[i] << ' ';
    out << '\n' << std::get<1>(result) << ' ' << std::get<2>(result) << ' ' << std::get<3>(result) << '\n';
    for (Eigen::Index i=0;i<std::get<4>(result).size();++i) out << std::get<4>(result).data()[i] << ' ';
    out << '\n';
}
bool equal(const Result& a, const Result& b) {
    return std::get<0>(a).rows()==std::get<0>(b).rows() && std::get<0>(a).cols()==std::get<0>(b).cols()
        && (std::get<0>(a)-std::get<0>(b)).cwiseAbs().maxCoeff()<=1e-4
        && std::abs(std::get<1>(a)-std::get<1>(b))<=1e-4 && std::abs(std::get<2>(a)-std::get<2>(b))<=1e-4
        && std::abs(std::get<3>(a)-std::get<3>(b))<=1e-4
        && std::get<4>(a).rows()==std::get<4>(b).rows() && std::get<4>(a).cols()==std::get<4>(b).cols()
        && (std::get<4>(a).array()==std::get<4>(b).array()).all();
}
// テストで変更した公開設定とOpenCVの実スレッド設定は、例外時も復元する。
struct Settings {
    int threads=cv::getNumThreads(),size=DfD::DfDDefaults::maxKernelSize,samples=DfD::DfDDefaults::depthSamplingNum,iterations=DfD::DfDDefaults::goldenSectionMaxIteration;
    double near=DfD::DfDDefaults::nearDepth,far=DfD::DfDDefaults::farDepth,tolerance=DfD::DfDDefaults::goldenSectionTolerance;
    ~Settings() {
        cv::setNumThreads(threads);DfD::DfDDefaults::maxKernelSize=size;DfD::DfDDefaults::depthSamplingNum=samples;
        DfD::DfDDefaults::goldenSectionMaxIteration=iterations;DfD::DfDDefaults::nearDepth=near;
        DfD::DfDDefaults::farDepth=far;DfD::DfDDefaults::goldenSectionTolerance=tolerance;
    }
};
}
int main(int argc, char** argv) {
    Settings saved;
    std::cout << std::setprecision(17);
    const bool snapshot=argc==3 && std::string(argv[1])=="--snapshot";
    const bool reference=argc==3 && std::string(argv[1])=="--reference";
    if (!snapshot && !reference) { std::cerr << "実逐次版との比較ファイルを--snapshotまたは--referenceで指定してください\n"; return 1; }
    std::cout << "OpenCVバージョン: " << CV_VERSION << "\nOpenCVビルド情報:\n" << cv::getBuildInformation()
              << "\nC++コンパイラ: " << __VERSION__ << "\nhardware_concurrency: " << std::thread::hardware_concurrency() << '\n';
    cv::setNumThreads(4);
    // バックエンド診断だけで複数の実スレッドIDを採取し、実装に観測用APIを追加しない。
    std::mutex mutex;
    std::set<std::thread::id> ids;
    cv::parallel_for_(cv::Range(0,128),[&](const cv::Range& range) {
        { std::lock_guard<std::mutex> lock(mutex);ids.insert(std::this_thread::get_id()); }
        const auto until=std::chrono::steady_clock::now()+std::chrono::milliseconds(2);
        while (std::chrono::steady_clock::now()<until) std::this_thread::yield();
        (void)range;
    });
    std::cout << "並列バックエンド診断: スレッド設定=" << cv::getNumThreads() << "、観測した実スレッド数=" << ids.size()
              << (ids.size()>1 ? "（複数スレッド利用可能）\n" : "（並列実行・速度評価は未検証）\n");
    // 性能入力は5枚・3チャネル・64×96。小規模な既知値テストは専用テストで別に実施する。
    constexpr Eigen::Index K=5,C=3,H=64,W=96;
    Eigen::Tensor<double,3> image(C,H,W);
    Eigen::Tensor<double,4> images(K,C,H,W);
    for (Eigen::Index c=0;c<C;++c) for (Eigen::Index y=0;y<H;++y) for (Eigen::Index x=0;x<W;++x) {
        image(c,y,x)=(17*y+13*x+29*c)%256;
        for (Eigen::Index k=0;k<K;++k) images(k,c,y,x)=(19*y+7*x+31*c+11*k)%256;
    }
    Eigen::VectorXd focus(K);focus << 1.2,1.5,2.0,2.5,3.0;
    DfD::FocalStack stack(images,0.05,focus,0.01,0.000005);
    using namespace DfD::DfDDefaults;
    maxKernelSize=5;nearDepth=1;farDepth=3;depthSamplingNum=12;goldenSectionMaxIteration=6;goldenSectionTolerance=0;
    std::cout << "\n[統合テスト 1] 実逐次版・1スレッド・4スレッドの全5出力と性能\n対象関数: DfD::_optimizeDepthMap\n"
              << "概要: 実探索の同じ入力・設定で全5出力を比較し、処理部分だけを計測\n"
              << "入力: K=5,C=3,H=64,W=96、AIF=(17*y+13*x+29*c)%256、焦点画像=(19*y+7*x+31*c+11*k)%256\n"
              << "光学値: focalLength=0.05,focusDistance=[1.2,1.5,2,2.5,3],apertureDiameter=0.01,pixelSize=5e-6\n"
              << "設定: kernel=5,near=1,far=3,samples=12,iteration=6,tolerance=0\n"
              << "実行したコード: cv::setNumThreads(threads); DfD::_optimizeDepthMap(image,stack);\n"
              << "期待条件: 逐次版との深度・スカラー比較atol=1e-4,rtol=0、反復回数・shape完全一致、反復中の全5出力一致\n"
              << "期待出力: depthMap=(64,96)・全要素[1,3]、iterationMat=(64,96)・整数[1,6]、スカラーは有限、実逐次版の保存結果と一致\n";
    cv::setNumThreads(1);
    // ウォームアップと比較基準の実計算は計測区間へ含めない。
    const auto first=DfD::_optimizeDepthMap(image,stack);
    bool passed=std::get<0>(first).allFinite() && (std::get<0>(first).array()>=1).all() && (std::get<0>(first).array()<=3).all()
        && std::get<4>(first).rows()==H && std::get<4>(first).cols()==W && std::get<4>(first).allFinite()
        && (std::get<4>(first).array()>=1).all() && (std::get<4>(first).array()<=6).all();
    if (snapshot) { std::ofstream out(argv[2]);writeResult(out,first);passed=passed && bool(out); }
    if (reference) {
        std::ifstream in(argv[2]);Eigen::Index h=0,w=0;in>>h>>w;
        if (!in || h!=H || w!=W) return 1;
        Result old{Eigen::MatrixXd(h,w),0,0,0,Eigen::MatrixXd(h,w)};
        for (Eigen::Index i=0;i<h*w;++i) in >> std::get<0>(old).data()[i];
        in >> std::get<1>(old) >> std::get<2>(old) >> std::get<3>(old);
        for (Eigen::Index i=0;i<h*w;++i) in >> std::get<4>(old).data()[i];
        passed=passed && bool(in) && equal(first,old);
        std::cout << "変更前実逐次版の全5出力との比較: " << (passed?"一致":"不一致") << '\n';
    }
    double singleTime=0;
    for (int threads : {1,4}) {
        cv::setNumThreads(threads);
        // 各スレッド設定でもウォームアップしてから同じ関数のみを3回計測する。
        const auto warm=DfD::_optimizeDepthMap(image,stack);
        passed=passed && equal(first,warm);
        std::vector<double> times;
        for (int repeat=0;repeat<3;++repeat) {
            const auto start=std::chrono::steady_clock::now();
            const auto result=DfD::_optimizeDepthMap(image,stack);
            const double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            times.push_back(seconds);passed=passed && equal(first,result);
            std::cout << "実際: threads=" << threads << ", repeat=" << repeat+1 << ", seconds=" << seconds << ", 全5出力=" << (equal(first,result)?"一致":"不一致") << '\n';
            if (!passed) { std::cout << "[統合テスト 1] 不合格\n統合テスト: 0/1件合格\n"; return 1; }
        }
        std::sort(times.begin(),times.end());
        if (threads==1) singleTime=times[1];
        std::cout << "処理時間中央値: threads=" << threads << ", seconds=" << times[1] << '\n';
        if (threads==4 && ids.size()>1) std::cout << "1対4スレッドの実測比率: " << singleTime/times[1] << '\n';
    }
    std::cout << "実際の出力: depthMap=(" << std::get<0>(first).rows() << ',' << std::get<0>(first).cols() << "), min=" << std::get<0>(first).minCoeff() << ", max=" << std::get<0>(first).maxCoeff()
              << ", optNear=" << std::get<1>(first) << ", optFar=" << std::get<2>(first) << ", MSE=" << std::get<3>(first)
              << ", iterationMat min=" << std::get<4>(first).minCoeff() << ", max=" << std::get<4>(first).maxCoeff()
              << "\n期待出力との比較: " << (passed?"一致":"不一致") << "\n[統合テスト 1] " << (passed?"合格":"不合格")
              << "\n個別テスト: 0/0件合格\n統合テスト: " << (passed?1:0) << "/1件合格\n異常系テスト: 0/0件合格\n全体: " << (passed?1:0) << "/1件合格\n";
    return passed?0:1;
}
