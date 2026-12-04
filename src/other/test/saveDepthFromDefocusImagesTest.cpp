#include "depthFromDefocus.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <sstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Image = Eigen::Tensor<double,3>;
namespace {
// shape違反の入力も、確認対象のshape以外は正常な有限値で初期化する。
Image filledImage(Eigen::Index channels, Eigen::Index height, Eigen::Index width) {
    Image image(channels,height,width);
    image.setConstant(32.0);
    return image;
}

// 入力・期待値準備だけを行う。対象の変換処理は模倣しない。
cv::Mat pixels(int rows, int cols, const std::vector<std::array<int,3>>& values) {
    cv::Mat result(rows,cols,CV_8UC3);
    for (int y=0;y<rows;++y) for (int x=0;x<cols;++x)
        for (int c=0;c<3;++c) result.at<cv::Vec3b>(y,x)[c]=static_cast<std::uint8_t>(values[y*cols+x][c]);
    return result;
}
void show(const Image& image) {
    std::cout << "AIFImage shape=(" << image.dimension(0) << ',' << image.dimension(1) << ',' << image.dimension(2) << ")\n";
    for (Eigen::Index c=0;c<image.dimension(0);++c) {
        Eigen::Tensor<double,2> plane=image.chip(c,0);
        std::cout << "チャネル " << c << ":\n" << plane << '\n';
    }
}
std::string bytes(const fs::path& path) {
    std::ifstream input(path,std::ios::binary);
    if (!input) throw std::runtime_error("テスト画像を読み取れません");
    return {std::istreambuf_iterator<char>(input),std::istreambuf_iterator<char>()};
}
// 既存エントリは種類と内容を記録して、呼び出し後の非上書きを比較する。
std::map<std::string,std::string> snapshot(const fs::path& path) {
    std::map<std::string,std::string> state;
    if (!fs::is_directory(path)) return state;
    for (const auto& entry:fs::directory_iterator(path)) {
        const auto type=entry.symlink_status().type();
        std::string value=std::to_string(static_cast<int>(type))+":";
        if (type==fs::file_type::regular) value+=bytes(entry.path());
        if (type==fs::file_type::symlink) value+=fs::read_symlink(entry.path()).string();
        state[entry.path().filename().string()]=value;
    }
    return state;
}
cv::Mat readRGB(const fs::path& path) {
    cv::Mat bgr=cv::imread(path.string(),cv::IMREAD_UNCHANGED),rgb;
    if (bgr.type()!=CV_8UC3 || bgr.empty()) throw std::runtime_error("PNGが8bit3チャネルではありません");
    cv::cvtColor(bgr,rgb,cv::COLOR_BGR2RGB);
    return rgb;
}
bool same(const cv::Mat& a,const cv::Mat& b) {
    return a.type()==b.type() && a.size()==b.size() && cv::norm(a,b,cv::NORM_INF)==0;
}
bool sameInput(const Image& a,const Image& b) {
    if (a.dimensions()!=b.dimensions()) return false;
    for (Eigen::Index i=0;i<a.size();++i) if (a.data()[i]!=b.data()[i]) return false;
    return true;
}
std::string filename(const char* prefix,int number) {
    std::ostringstream output;
    output<<prefix<<std::setw(4)<<std::setfill('0')<<number<<".png";
    return output.str();
}
void header(const char* kind,int number,const char* name,const Eigen::MatrixXd& depth,
            const Image& aif,const std::string& directory) {
    std::cout<<"\n["<<kind<<' '<<number<<"] "<<name
             <<"\n対象関数: dfd::Output::saveDepthFromDefocusImages()"
             <<"\nテスト内容の概要: "<<name<<"\n入力 depthMap:\n"<<depth<<'\n';
    show(aif);
    std::cout<<"入力 directoryPath: "<<directory
             <<"\n入力 DfDDefaults: nearDepth="<<dfd::DfDDefaults::nearDepth<<", farDepth="<<dfd::DfDDefaults::farDepth
             <<"\n実行したコード: dfd::Output::saveDepthFromDefocusImages(depth, aif, directory);\n";
}
bool report(bool passed) {
    std::cout<<"期待出力との比較: "<<(passed?"一致":"不一致")<<"\n判定: "<<(passed?"合格":"不合格")<<std::endl;
    return passed;
}
// 対象を直接実行し、生成されたPNGを読み戻して固定期待値と比較する。
bool normal(const char* kind,int number,const char* name,const Eigen::MatrixXd& depth,
            const Image& aif,const fs::path& directory,const cv::Mat& expectedAIF,
            const cv::Mat& expectedDepth,int first=1,int repeats=1) {
    header(kind,number,name,depth,aif,directory.string());
    std::cout<<"期待条件: PNG2枚/回、共通の最小未使用連番、全画素の完全一致、入力不変、既存エントリ不変"
             <<"\n期待出力 AIF(RGB):\n"<<expectedAIF<<"\n期待出力 深度(RGB):\n"<<expectedDepth<<'\n';
    const Eigen::MatrixXd beforeDepth=depth;
    const Image beforeAIF=aif;
    auto previous=snapshot(directory);
    bool passed=true;
    try {
        for (int run=0;run<repeats;++run) {
            const int index=first+run;
            const std::string aifName=filename("AIFImage_",index),depthName=filename("depthColor_",index);
            std::cout<<"期待ファイル名: "<<aifName<<", "<<depthName<<'\n';
            // 対象の実行: 既存の補助関数をそのまま使う実装へ入力する。
            dfd::Output::saveDepthFromDefocusImages(depth,aif,directory.string());
            const auto after=snapshot(directory);
            std::cout<<"実際のファイル名:";
            for (const auto& entry:after) std::cout<<' '<<entry.first;
            std::cout<<'\n';
            const cv::Mat actualAIF=readRGB(directory/aifName),actualDepth=readRGB(directory/depthName);
            std::cout<<"実際の出力 AIF(RGB):\n"<<actualAIF<<"\n実際の出力 深度(RGB):\n"<<actualDepth<<'\n';
            // 期待結果・不変条件: 以前の画像とエントリが変わらず、2枚だけ増えることも確認する。
            passed=passed && same(actualAIF,expectedAIF) && same(actualDepth,expectedDepth)
                  && after.size()==previous.size()+2 && (depth.array()==beforeDepth.array()).all()
                  && sameInput(aif,beforeAIF);
            for (const auto& entry:previous)
                passed=passed && after.count(entry.first) && after.at(entry.first)==entry.second;
            previous=after;
            if (!passed) break;
        }
    } catch (const std::exception& error) {
        std::cout<<"実際の出力: 想定外例外: "<<error.what()<<'\n';passed=false;
    }
    return report(passed);
}
// 通常の異常入力準備と比較。例外・出力画像を差し替えたり変更したりしない。
bool abnormal(int number,const char* name,const Eigen::MatrixXd& depth,const Image& aif,
              const std::string& directory,const std::string& message,bool io=false) {
    header("異常系テスト",number,name,depth,aif,directory);
    const fs::path path(directory);
    const bool existed=!directory.empty() && fs::exists(path);
    const auto before=directory.empty()?std::map<std::string,std::string>{}:snapshot(path);
    std::cout<<"期待条件: "<<(io?"std::runtime_error":"std::invalid_argument")
             <<"と日本語メッセージの一致、保存先の状態不変"
             <<"\n期待出力: "<<(io?"std::runtime_error: ":"std::invalid_argument: ")<<message<<'\n';
    bool passed=false;
    try {
        // 対象の実行: 1条件だけを不正にした入力を実関数へ直接渡す。
        dfd::Output::saveDepthFromDefocusImages(depth,aif,directory);
        std::cout<<"実際の出力: 例外なし\n";
    } catch (const std::invalid_argument& error) {
        std::cout<<"実際の出力: std::invalid_argument: "<<error.what()<<'\n';
        passed=!io && error.what()==message;
    } catch (const std::runtime_error& error) {
        std::cout<<"実際の出力: std::runtime_error: "<<error.what()<<'\n';
        passed=io && error.what()==message;
    } catch (const std::exception& error) {
        std::cout<<"実際の出力: 想定外例外: "<<error.what()<<'\n';
    }
    if (!directory.empty()) passed=passed && existed==fs::exists(path) && snapshot(path)==before;
    return report(passed);
}
} // namespace

int main() {
    // 入力準備: テスト専用のdata配下へ新規ディレクトリを作り、既存データには触れない。
    const fs::path root=fs::path("data/test_inputs/saveDepthFromDefocusImages")/
        std::to_string(std::chrono::high_resolution_clock::now().time_since_epoch().count());
    fs::create_directories(root);
    const double originalNear=dfd::DfDDefaults::nearDepth,originalFar=dfd::DfDDefaults::farDepth;
    dfd::DfDDefaults::nearDepth=1;dfd::DfDDefaults::farDepth=3;
    int individual=0,integration=0,invalid=0;
    const auto finish=[&]() {
        dfd::DfDDefaults::nearDepth=originalNear;dfd::DfDDefaults::farDepth=originalFar;
        std::cout<<"\n個別テスト: "<<individual<<"/8件合格\n統合テスト: "<<integration
                 <<"/1件合格\n異常系テスト: "<<invalid<<"/30件合格\n全体: "<<individual+integration+invalid<<"/39件合格\n"
                 <<"未検証: 実入力で再現できないOpenCV内部例外・2枚目だけの保存失敗。\n";
        const bool passed=individual==8 && integration==1 && invalid==30;
        if (!passed) std::cout<<"最初の不合格で停止。後続ケースは未実行。\n";
        std::cout<<"生成画像の保存先: "<<root<<'\n';
        return passed?0:1;
    };
    Eigen::MatrixXd depth(1,3);depth<<1,2,3;
    Image aif(3,1,3);aif.setValues({{{255,10.9,0}},{{0,20.1,128}},{{0,30.8,255}}});
    const cv::Mat expectedAIF=pixels(1,3,{{255,0,0},{10,20,30},{0,128,255}});
    const cv::Mat expectedDepth=pixels(1,3,{{48,18,59},{161,253,61},{122,4,3}});
    // [個別テスト 1] saveDepthFromDefocusImages: RGB、軸順、切り捨て、深度色の固定期待値。
    if (!normal("個別テスト",1,"PNG2枚の既知画素",depth,aif,root/"known",expectedAIF,expectedDepth)) return finish();
    ++individual;
    // [個別テスト 2] saveDepthFromDefocusImages: 連続2回保存し、前回のPNGを非上書き。
    if (!normal("個別テスト",2,"2回保存と非上書き",depth,aif,root/"repeat",expectedAIF,expectedDepth,1,2)) return finish();
    ++individual;
    // [個別テスト 3] saveDepthFromDefocusImages: AIF側だけ存在する番号を避け、最小の空き番号2を使用。
    const fs::path onlyAIF=root/"onlyAIF";fs::create_directory(onlyAIF);
    std::ofstream(onlyAIF/"AIFImage_0001.png")<<"existing AIF";
    std::ofstream(onlyAIF/"depthColor_0003.png")<<"existing later depth";
    if (!normal("個別テスト",3,"AIF側の占有と空き番号選択",depth,aif,onlyAIF,expectedAIF,expectedDepth,2)) return finish();
    ++individual;
    // [個別テスト 4] saveDepthFromDefocusImages: 深度画像側だけ存在する番号を回避。
    const fs::path onlyDepth=root/"onlyDepth";fs::create_directory(onlyDepth);
    std::ofstream(onlyDepth/"depthColor_0001.png")<<"existing depth";
    if (!normal("個別テスト",4,"深度側の占有",depth,aif,onlyDepth,expectedAIF,expectedDepth,2)) return finish();
    ++individual;
    // [個別テスト 5] saveDepthFromDefocusImages: 同名ディレクトリを回避。
    const fs::path occupiedDir=root/"occupiedDir";fs::create_directories(occupiedDir/"AIFImage_0001.png");
    if (!normal("個別テスト",5,"同名ディレクトリの回避",depth,aif,occupiedDir,expectedAIF,expectedDepth,2)) return finish();
    ++individual;
    // [個別テスト 6] saveDepthFromDefocusImages: リンク先がないシンボリックリンクを回避。
    const fs::path occupiedLink=root/"occupiedLink";fs::create_directory(occupiedLink);
    fs::create_symlink("missing.png",occupiedLink/"depthColor_0001.png");
    if (!normal("個別テスト",6,"リンク切れの同名エントリ回避",depth,aif,occupiedLink,expectedAIF,expectedDepth,2)) return finish();
    ++individual;
    // [個別テスト 7] saveDepthFromDefocusImages: 存在しない親階層も作成する。
    if (!normal("個別テスト",7,"親階層の作成",depth,aif,root/"nested"/"parent"/"images",expectedAIF,expectedDepth)) return finish();
    ++individual;
    // [個別テスト 8] saveDepthFromDefocusImages: 呼び出し時点の公開設定を使用する。
    dfd::DfDDefaults::farDepth=5;
    if (!normal("個別テスト",8,"DfDDefaultsの表示範囲変更",depth,aif,root/"settings",expectedAIF,
                pixels(1,3,{{48,18,59},{40,188,235},{161,253,61}}))) return finish();
    ++individual;
    dfd::DfDDefaults::nearDepth=originalNear;dfd::DfDDefaults::farDepth=originalFar;
    // [統合テスト 1] depthFromDefocus・_makeDepthColorImage・saveDepthFromDefocusImages: 実推定結果を直接保存する。
    std::cout<<"\n統合テスト入力準備: 実dfd::depthFromDefocus()を呼び出す。\n対象関数: dfd::depthFromDefocus(), dfd::Output::_makeDepthColorImage(), dfd::Output::saveDepthFromDefocusImages()\n入力: K=1,C=3,H=1,W=1、RGB=[10,20,30]、f=0.05、focus=[1]、aperture=0.01、pixelSize=1\n";
    Eigen::Tensor<double,4> focalImages(1,3,1,1);focalImages.setValues({{{{10}},{{20}},{{30}}}});
    Eigen::VectorXd focus(1);focus<<1;
    const dfd::FocalStack focalStack(focalImages,0.05,focus,0.01,1);
    const auto [estimatedDepth,estimatedAIF]=dfd::depthFromDefocus(focalStack);
    const auto color=dfd::Output::_makeDepthColorImage(estimatedDepth,originalNear,originalFar);
    cv::Mat inferredAIF(1,1,CV_8UC3),inferredColor(1,1,CV_8UC3);
    for (int c=0;c<3;++c) {
        inferredAIF.at<cv::Vec3b>(0,0)[c]=static_cast<std::uint8_t>(estimatedAIF(c,0,0));
        inferredColor.at<cv::Vec3b>(0,0)[c]=std::get<0>(color)(c,0,0);
    }
    if (!normal("統合テスト",1,"実深度推定結果の保存",estimatedDepth,estimatedAIF,root/"integration",inferredAIF,inferredColor)) return finish();
    ++integration;
    dfd::DfDDefaults::nearDepth=1;dfd::DfDDefaults::farDepth=3;

    const std::string invalidPath=(root/"mustNotExist").string();
    const char* shapeMessage="深度マップの高さと幅は1以上にしてください";
    const char* aifMessage="AIF画像は0以上255以下の有限値にしてください";
    const char* depthMessage="深度マップは正の有限値にしてください";
    const char* rangeMessage="表示範囲は0より大きい有限値でnearDepthよりfarDepthを大きくしてください";
    const double nan=std::numeric_limits<double>::quiet_NaN(),inf=std::numeric_limits<double>::infinity();
    // [異常系テスト 1] saveDepthFromDefocusImages: 保存先が空。
    if (!abnormal(1,"保存先が空",depth,aif,"","保存ディレクトリは空にできません")) return finish();
    ++invalid;
    // [異常系テスト 2] saveDepthFromDefocusImages: 深度の高さ0。
    if (!abnormal(2,"深度の高さ0",Eigen::MatrixXd(0,3),Image(3,0,3),invalidPath,shapeMessage)) return finish();
    ++invalid;
    // [異常系テスト 3] saveDepthFromDefocusImages: 深度の幅0。
    if (!abnormal(3,"深度の幅0",Eigen::MatrixXd(1,0),Image(3,1,0),invalidPath,shapeMessage)) return finish();
    ++invalid;
    // [異常系テスト 4] saveDepthFromDefocusImages: チャネル数1。
    if (!abnormal(4,"チャネル数1",depth,filledImage(1,1,3),invalidPath,"AIF画像のチャネル数は3にしてください")) return finish();
    ++invalid;
    // [異常系テスト 5] saveDepthFromDefocusImages: AIFの高さ不一致。
    if (!abnormal(5,"AIFの高さ不一致",depth,filledImage(3,2,3),invalidPath,"AIF画像と深度マップの高さ・幅が一致しません")) return finish();
    ++invalid;
    // [異常系テスト 6] saveDepthFromDefocusImages: AIFの幅不一致。
    if (!abnormal(6,"AIFの幅不一致",depth,filledImage(3,1,2),invalidPath,"AIF画像と深度マップの高さ・幅が一致しません")) return finish();
    ++invalid;
    {
    // [異常系テスト 7] saveDepthFromDefocusImages: AIF値が負値。
    Image badAIF=aif; badAIF(0,0,0)=-1;
    if (!abnormal(7,"AIF値が負値",depth,badAIF,invalidPath,aifMessage)) return finish();
    ++invalid;
    }
    {
    // [異常系テスト 8] saveDepthFromDefocusImages: AIF値が255超過。
    Image badAIF=aif; badAIF(0,0,0)=256;
    if (!abnormal(8,"AIF値が255超過",depth,badAIF,invalidPath,aifMessage)) return finish();
    ++invalid;
    }
    {
    // [異常系テスト 9] saveDepthFromDefocusImages: AIF値がNaN。
    Image badAIF=aif; badAIF(0,0,0)=nan;
    if (!abnormal(9,"AIF値がNaN",depth,badAIF,invalidPath,aifMessage)) return finish();
    ++invalid;
    }
    {
    // [異常系テスト 10] saveDepthFromDefocusImages: AIF値が正の無限大。
    Image badAIF=aif; badAIF(0,0,0)=inf;
    if (!abnormal(10,"AIF値が正の無限大",depth,badAIF,invalidPath,aifMessage)) return finish();
    ++invalid;
    }
    {
    // [異常系テスト 11] saveDepthFromDefocusImages: AIF値が負の無限大。
    Image badAIF=aif; badAIF(0,0,0)=-inf;
    if (!abnormal(11,"AIF値が負の無限大",depth,badAIF,invalidPath,aifMessage)) return finish();
    ++invalid;
    }
    {
    // [異常系テスト 12] saveDepthFromDefocusImages: 深度が0。
    Eigen::MatrixXd badDepth=depth; badDepth(0,0)=0;
    if (!abnormal(12,"深度が0",badDepth,aif,invalidPath,depthMessage)) return finish();
    ++invalid;
    }
    {
    // [異常系テスト 13] saveDepthFromDefocusImages: 深度が負値。
    Eigen::MatrixXd badDepth=depth; badDepth(0,0)=-1;
    if (!abnormal(13,"深度が負値",badDepth,aif,invalidPath,depthMessage)) return finish();
    ++invalid;
    }
    {
    // [異常系テスト 14] saveDepthFromDefocusImages: 深度がNaN。
    Eigen::MatrixXd badDepth=depth; badDepth(0,0)=nan;
    if (!abnormal(14,"深度がNaN",badDepth,aif,invalidPath,depthMessage)) return finish();
    ++invalid;
    }
    {
    // [異常系テスト 15] saveDepthFromDefocusImages: 深度が正の無限大。
    Eigen::MatrixXd badDepth=depth; badDepth(0,0)=inf;
    if (!abnormal(15,"深度が正の無限大",badDepth,aif,invalidPath,depthMessage)) return finish();
    ++invalid;
    }
    {
    // [異常系テスト 16] saveDepthFromDefocusImages: 深度が負の無限大。
    Eigen::MatrixXd badDepth=depth; badDepth(0,0)=-inf;
    if (!abnormal(16,"深度が負の無限大",badDepth,aif,invalidPath,depthMessage)) return finish();
    ++invalid;
    }
    // [異常系テスト 17] saveDepthFromDefocusImages: nearDepthが0。
    dfd::DfDDefaults::nearDepth=0;
    if (!abnormal(17,"nearDepthが0",depth,aif,invalidPath,rangeMessage)) return finish();
    ++invalid;
    // [異常系テスト 18] saveDepthFromDefocusImages: nearDepthが負値。
    dfd::DfDDefaults::nearDepth=-1;
    if (!abnormal(18,"nearDepthが負値",depth,aif,invalidPath,rangeMessage)) return finish();
    ++invalid;
    // [異常系テスト 19] saveDepthFromDefocusImages: nearDepthがNaN。
    dfd::DfDDefaults::nearDepth=nan;
    if (!abnormal(19,"nearDepthがNaN",depth,aif,invalidPath,rangeMessage)) return finish();
    ++invalid;
    // [異常系テスト 20] saveDepthFromDefocusImages: nearDepthが正の無限大。
    dfd::DfDDefaults::nearDepth=inf;
    if (!abnormal(20,"nearDepthが正の無限大",depth,aif,invalidPath,rangeMessage)) return finish();
    ++invalid;
    // [異常系テスト 21] saveDepthFromDefocusImages: nearDepthが負の無限大。
    dfd::DfDDefaults::nearDepth=-inf;
    if (!abnormal(21,"nearDepthが負の無限大",depth,aif,invalidPath,rangeMessage)) return finish();
    ++invalid;
    dfd::DfDDefaults::nearDepth=1;
    // [異常系テスト 22] saveDepthFromDefocusImages: farDepthが0。
    dfd::DfDDefaults::farDepth=0;
    if (!abnormal(22,"farDepthが0",depth,aif,invalidPath,rangeMessage)) return finish();
    ++invalid;
    // [異常系テスト 23] saveDepthFromDefocusImages: farDepthが負値。
    dfd::DfDDefaults::farDepth=-1;
    if (!abnormal(23,"farDepthが負値",depth,aif,invalidPath,rangeMessage)) return finish();
    ++invalid;
    // [異常系テスト 24] saveDepthFromDefocusImages: farDepthがNaN。
    dfd::DfDDefaults::farDepth=nan;
    if (!abnormal(24,"farDepthがNaN",depth,aif,invalidPath,rangeMessage)) return finish();
    ++invalid;
    // [異常系テスト 25] saveDepthFromDefocusImages: farDepthが正の無限大。
    dfd::DfDDefaults::farDepth=inf;
    if (!abnormal(25,"farDepthが正の無限大",depth,aif,invalidPath,rangeMessage)) return finish();
    ++invalid;
    // [異常系テスト 26] saveDepthFromDefocusImages: farDepthが負の無限大。
    dfd::DfDDefaults::farDepth=-inf;
    if (!abnormal(26,"farDepthが負の無限大",depth,aif,invalidPath,rangeMessage)) return finish();
    ++invalid;
    dfd::DfDDefaults::farDepth=3;
    // [異常系テスト 27] saveDepthFromDefocusImages: 表示範囲が同値。
    dfd::DfDDefaults::nearDepth=3;
    if (!abnormal(27,"表示範囲が同値",depth,aif,invalidPath,rangeMessage)) return finish();
    ++invalid;
    // [異常系テスト 28] saveDepthFromDefocusImages: 表示範囲が逆転。
    dfd::DfDDefaults::nearDepth=4;
    if (!abnormal(28,"表示範囲が逆転",depth,aif,invalidPath,rangeMessage)) return finish();
    ++invalid;
    dfd::DfDDefaults::nearDepth=1;
    const fs::path filePath=root/"fileAsDirectory";std::ofstream(filePath)<<"existing file";
    // [異常系テスト 29] saveDepthFromDefocusImages: 通常ファイルを保存先へ指定。
    if (!abnormal(29,"通常ファイルを保存先へ指定",depth,aif,filePath.string(),"保存ディレクトリを使用できません: "+filePath.string(),true)) return finish();
    ++invalid;
    // [異常系テスト 30] saveDepthFromDefocusImages: 実際に書き込み不能な専用ディレクトリでI/O失敗を確認。
    const fs::path readOnly=root/"readOnly";fs::create_directory(readOnly);
    const auto originalPermissions=fs::status(readOnly).permissions();
    fs::permissions(readOnly,fs::perms::owner_read|fs::perms::owner_exec);
    const bool denied=abnormal(30,"書き込み権限なし",depth,aif,readOnly.string(),
        "画像を保存できません: "+(readOnly/"AIFImage_0001.png").string(),true);
    // 通常のテスト環境後片付け: 専用ディレクトリの権限を戻してから判定する。
    fs::permissions(readOnly,originalPermissions);
    if (!denied) return finish();
    ++invalid;
    return finish();
}
