#include "depthFromDefocus.hpp"
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace fs = std::filesystem;
int main() {
    int individual=0, integration=0, abnormal=0;
    const fs::path parent="data/test_inputs/loadOpticalParametersFromDirectory";
    fs::create_directories(parent);
    const fs::path root=parent/std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    if (!fs::create_directory(root)) throw std::runtime_error("新規テストディレクトリを作成できません");
    const fs::path file=root/"params.json";
    const std::string directory=root.string();
    // 入力準備: 整数・小数・指数表記と、並べ替えを検出できる合焦距離を用いる。
    const std::string valid=R"({"focalLength":0.05,"focusDistance":[3,1.5,2],"apertureDiameter":1,"pixelSize":5e-6})";
    auto finish=[&]() {
        std::cout << "\n個別テスト: " << individual << "/1件合格\n統合テスト: " << integration
                  << "/1件合格\n異常系テスト: " << abnormal << "/12件合格\n全体: " << individual+integration+abnormal << "/14件合格\n";
        if (individual+integration+abnormal<14) std::cout << "最初の不合格で停止。後続未実行。\n";
        fs::remove_all(root);return individual==1 && integration==1 && abnormal==12 ? 0 : 1;
    };
    auto write=[&](const std::string& text) {
        std::ofstream output(file);output << text;
        if (!output) throw std::runtime_error("テストJSONを書き込めません");
    };
    auto heading=[&](const char* category,int number,const std::string& name,const std::string& json) {
        std::cout << "\n[" << category << ' ' << number << "] " << name
                  << "\n対象関数: DfD::Input::loadOpticalParametersFromDirectory\n概要: " << name
                  << "\n入力 directoryPath: " << directory << "\n入力 params.json: " << json
                  << "\n実行コード: DfD::Input::loadOpticalParametersFromDirectory(directoryPath);\n";
    };
    auto compare=[](const char* category,int number,bool passed) {
        std::cout << "期待出力との比較: " << (passed?"一致":"不一致") << "\n[" << category << ' ' << number << "] " << (passed?"合格":"不合格") << '\n';
        return passed;
    };
    try {
        // [個別テスト 1] DfD::Input::loadOpticalParametersFromDirectory: 固定JSONを直接入力し4戻り値を比較する。
        write(valid);heading("個別テスト",1,"4パラメータと配列順の保持",valid);
        std::cout << "期待条件: tuple<double,VectorXd,double,double>、VectorXd(3)、rtol=0・atol=1e-4、入力文字列保持\n期待出力: focalLength=0.05, focusDistance=[3,1.5,2], apertureDiameter=1, pixelSize=0.000005\n";
        const std::string before=directory;
        const auto result=DfD::Input::loadOpticalParametersFromDirectory(directory);
        static_assert(std::is_same_v<std::remove_cv_t<decltype(result)>,std::tuple<double,Eigen::VectorXd,double,double>>);
        const auto& [f,focus,aperture,pixel]=result;
        std::cout << "実際の出力: focalLength=" << f << ", focusDistance=[" << focus.transpose()
                  << "], apertureDiameter=" << aperture << ", pixelSize=" << pixel << '\n';
        // 期待値は読み込み処理で生成せず、固定数値で比較する。
        bool passed=directory==before && std::abs(f-0.05)<=1e-4 && focus.size()==3
            && std::abs(aperture-1)<=1e-4 && std::abs(pixel-0.000005)<=1e-4;
        if (focus.size()==3) passed=passed && std::abs(focus(0)-3)<=1e-4 && std::abs(focus(1)-1.5)<=1e-4 && std::abs(focus(2)-2)<=1e-4;
        if (!compare("個別テスト",1,passed)) return finish();++individual;
        // [統合テスト 1] DfD::FocalStack: 読み込んだ値をそのまま実クラスへ渡し、プロパティを比較する。
        heading("統合テスト",1,"FocalStackの光学プロパティへ直接接続",valid);
        std::cout << "対象クラス: DfD::FocalStack\n入力画像: Tensor<double,4>(3,1,1,1)、各画素0\n実行コード: DfD::FocalStack(images,f,focus,aperture,pixel);\n期待条件: 光学値と合焦距離順を保持\n期待出力: focalLength=0.05, focusDistance=[3,1.5,2], apertureDiameter=1, pixelSize=0.000005\n";
        Eigen::Tensor<double,4> images(3,1,1,1);images.setZero();
        const DfD::FocalStack stack(images,f,focus,aperture,pixel);
        std::cout << "実際の出力: focalLength=" << stack.focalLength << ", focusDistance=[" << stack.focusDistance.transpose()
                  << "], apertureDiameter=" << stack.apertureDiameter << ", pixelSize=" << stack.pixelSize << '\n';
        passed=std::abs(stack.focalLength-0.05)<=1e-4 && stack.focusDistance.size()==3
            && std::abs(stack.focusDistance(0)-3)<=1e-4 && std::abs(stack.focusDistance(1)-1.5)<=1e-4
            && std::abs(stack.focusDistance(2)-2)<=1e-4 && std::abs(stack.apertureDiameter-1)<=1e-4 && std::abs(stack.pixelSize-0.000005)<=1e-4;
        if (!compare("統合テスト",1,passed)) return finish();++integration;
        auto error=[&](int number,const std::string& name,const std::string& json,const std::string& expected,bool missing=false) {
            if (missing) fs::remove(file);else write(json);
            heading("異常系テスト",number,name,missing?"ファイルなし":json);
            std::cout << "期待条件: 例外型・日本語メッセージの完全一致\n期待出力: std::runtime_error: " << expected << '\n';
            bool ok=false;
            try { const auto unexpected=DfD::Input::loadOpticalParametersFromDirectory(directory);(void)unexpected;std::cout << "実際の出力: 例外なし\n"; }
            catch (const std::runtime_error& e) {std::cout << "実際の出力: std::runtime_error: " << e.what() << '\n';ok=expected==e.what();}
            catch (const std::exception& e) {std::cout << "実際の出力: 想定外例外: " << e.what() << '\n';}
            if (!compare("異常系テスト",number,ok)) return false;++abnormal;return true;
        };
        // [異常系テスト 1] DfD::Input::loadOpticalParametersFromDirectory: ファイルが存在しない。
        if (!error(1,"params.jsonなし","","光学パラメータファイルを読み込めません: "+file.string(),true)) return finish();
        // [異常系テスト 2] DfD::Input::loadOpticalParametersFromDirectory: 閉じていないJSONを解析する。
        if (!error(2,"JSON構文不正","{","光学パラメータのJSONが不正です: "+file.string())) return finish();
        const std::string keys[]={"focalLength","focusDistance","apertureDiameter","pixelSize"};
        const std::string values[]={"0.05","[3,1.5,2]","1","5e-6"};
        // [異常系テスト 3〜6] DfD::Input::loadOpticalParametersFromDirectory: 必須キーを1個ずつ除外する。
        for (int absent=0;absent<4;++absent) {
            std::string json="{";
            for (int i=0;i<4;++i) if (i!=absent) {if(json.size()>1) json+=",";json+="\""+keys[i]+"\":"+values[i];}
            json+="}";
            if (!error(3+absent,"必須キー欠落: "+keys[absent],json,"必須パラメータがありません: "+keys[absent])) return finish();
        }
        // [異常系テスト 7〜9] DfD::Input::loadOpticalParametersFromDirectory: 単一数値の型を1個ずつ不正にする。
        const int scalarIndices[]={0,2,3};
        for (int j=0;j<3;++j) {
            const int target=scalarIndices[j];std::string json="{";
            for(int i=0;i<4;++i) {if(i) json+=",";json+="\""+keys[i]+"\":"+(i==target?"\"wrong\"":values[i]);}json+="}";
            if (!error(7+j,"単一値の型違反: "+keys[target],json,"パラメータの型が不正です: "+keys[target])) return finish();
        }
        // [異常系テスト 10] DfD::Input::loadOpticalParametersFromDirectory: 配列へ単一数値を渡す。
        if (!error(10,"focusDistanceが配列以外",R"({"focalLength":0.05,"focusDistance":3,"apertureDiameter":1,"pixelSize":5e-6})","パラメータの型が不正です: focusDistance")) return finish();
        // [異常系テスト 11] DfD::Input::loadOpticalParametersFromDirectory: 配列内の1要素だけ文字列にする。
        if (!error(11,"focusDistanceの要素型違反",R"({"focalLength":0.05,"focusDistance":[3,"wrong",2],"apertureDiameter":1,"pixelSize":5e-6})","パラメータの型が不正です: focusDistance")) return finish();
        // [異常系テスト 12] DfD::Input::loadOpticalParametersFromDirectory: JSONルートがオブジェクト以外。
        if (!error(12,"ルートが配列","[1,2]","光学パラメータのJSONが不正です: "+file.string())) return finish();
    } catch (const std::exception& e) {std::cout << "想定外例外: " << e.what() << '\n';}
    return finish();
}
