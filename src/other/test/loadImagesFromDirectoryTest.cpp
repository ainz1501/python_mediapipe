#include "depthFromDefocus.hpp"
#include <opencv2/imgcodecs.hpp>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace fs = std::filesystem;
namespace {
// 入力準備: 実OpenCVで画像ファイルを保存する。対象実装の置換は行わない。
void writeImage(const fs::path& path,const cv::Mat& bgr) {
    std::cout << "入力画像作成: " << path << "\n保存前画素（OpenCVのBGR/BGRA/グレー）:\n" << bgr << '\n';
    if(!cv::imwrite(path.string(),bgr,{cv::IMWRITE_JPEG_QUALITY,100})) throw std::runtime_error("テスト画像を保存できません");
}
void show(const char* name,const Eigen::Tensor<double,4>& t) {
    std::cout << name << " shape=(" << t.dimension(0) << ',' << t.dimension(1) << ',' << t.dimension(2) << ',' << t.dimension(3) << ")\n";
    for(Eigen::Index k=0;k<t.dimension(0);++k) {
        Eigen::Tensor<double,3> chw=t.chip(k,0);
        for(Eigen::Index c=0;c<t.dimension(1);++c) {
            Eigen::Tensor<double,2> plane=chw.chip(c,0);std::cout << "K=" << k << ",RGBチャネル=" << c << '\n' << plane << '\n';
        }
    }
}
void showNames(const char* name, const std::vector<std::string>& filenames) {
    std::cout << name << ": [";
    for (std::size_t i=0;i<filenames.size();++i) std::cout << (i ? ", " : "") << filenames[i];
    std::cout << "]\n";
}
// 実関数へパスと拡張子を直接渡し、画像・ファイル名または日本語例外を比較する。
bool run(const char* category,int number,const char* name,const fs::path& path,const std::string& extension,
         const Eigen::Tensor<double,4>* expected,const std::string& error="",bool invalid=false,double tolerance=0,
         const std::vector<std::string>& expectedFilenames={}) {
    const std::string directory=path.string(),beforeDirectory=directory,beforeExtension=extension;
    std::cout << "\n[" << category << ' ' << number << "] " << name << "\n対象関数: DfD::Input::loadImagesFromDirectory\n概要: " << name
              << "\n入力 directoryPath: " << directory << "\n入力 extension: " << extension
              << "\n実行コード: DfD::Input::loadImagesFromDirectory(directoryPath,extension);\n期待条件: Tensor<double,4>(K,3,H,W)、RGB・有限・[0,255]、全画素の固定期待値、または指定例外\n";
    if(expected) {show("期待出力",*expected);showNames("期待ファイル名",expectedFilenames);std::cout << "絶対許容誤差: " << tolerance << '\n';}
    else std::cout << "期待出力: " << (invalid?"std::invalid_argument: ":"std::runtime_error: ") << error << '\n';
    bool passed=false;
    try {
        const auto result=DfD::Input::loadImagesFromDirectory(directory,extension);
        static_assert(std::is_same_v<std::remove_cv_t<decltype(result)>,
                      std::pair<Eigen::Tensor<double,4>,std::vector<std::string>>>);
        const auto& actual=result.first;
        showNames("実際のファイル名",result.second);
        show("実際の出力",actual);
        passed=expected && actual.dimensions()==expected->dimensions()
            && result.second==expectedFilenames && result.second.size()==static_cast<std::size_t>(actual.dimension(0));
        if(passed) for(Eigen::Index i=0;i<actual.size();++i) passed=passed && std::isfinite(actual.data()[i])
            && actual.data()[i]>=0 && actual.data()[i]<=255 && std::abs(actual.data()[i]-expected->data()[i])<=tolerance;
    } catch(const std::invalid_argument& e) {
        std::cout << "実際の出力: std::invalid_argument: " << e.what() << '\n';passed=!expected && invalid && error==e.what();
    } catch(const std::runtime_error& e) {
        std::cout << "実際の出力: std::runtime_error: " << e.what() << '\n';passed=!expected && !invalid && error==e.what();
    } catch(const std::exception& e) {std::cout << "想定外例外: " << e.what() << '\n';}
    passed=passed && directory==beforeDirectory && extension==beforeExtension;
    std::cout << "期待出力との比較: " << (passed?"一致":"不一致") << "\n[" << category << ' ' << number << "] " << (passed?"合格":"不合格") << '\n';return passed;
}
}
int main() {
    int individual=0,integration=0,abnormal=0;
    // 既存データを変更しないよう、一意な新規ディレクトリだけを使用する。
    const fs::path parent="data/test_inputs/loadImagesFromDirectory";fs::create_directories(parent);
    const fs::path root=parent/std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    if(!fs::create_directory(root)) throw std::runtime_error("新規テストディレクトリを作成できません");
    auto finish=[&]() {
        std::cout << "\n個別テスト: " << individual << "/5件合格\n統合テスト: " << integration << "/1件合格\n異常系テスト: " << abnormal << "/6件合格\n全体: " << individual+integration+abnormal << "/12件合格\n";
        if(individual+integration+abnormal<12) std::cout << "最初の不合格で停止。後続は未実行。\n";
        // この実行で作成できたroot配下だけを削除する。
        fs::remove_all(root);return individual==5&&integration==1&&abnormal==6?0:1;
    };
    const fs::path colors=root/"色の画像";fs::create_directory(colors);
    cv::Mat first(2,1,CV_8UC3),second(2,1,CV_8UC3);first.at<cv::Vec3b>(0,0)={3,2,1};first.at<cv::Vec3b>(1,0)={6,5,4};
    second.at<cv::Vec3b>(0,0)={9,8,7};second.at<cv::Vec3b>(1,0)={12,11,10};
    writeImage(colors/"2.png",second);writeImage(colors/"10.png",first);
    writeImage(colors/"ignored.jpg",cv::Mat(1,1,CV_8UC3,cv::Scalar(255,255,255)));
    fs::create_directory(colors/"nested");writeImage(colors/"nested"/"0.png",cv::Mat(1,1,CV_8UC3,cv::Scalar(99,99,99)));
    {std::ofstream ignored(colors/"ignored.txt");ignored << "画像以外";}
    Eigen::Tensor<double,4> expected(2,3,2,1);expected.setValues({{{{1},{4}},{{2},{5}},{{3},{6}}},{{{7},{10}},{{8},{11}},{{9},{12}}}});
    // [個別テスト 1] DfD::Input::loadImagesFromDirectory: 作成順と異なる辞書順・拡張子選択・非再帰・RGB。
    if(!run("個別テスト",1,"辞書順10→2とRGB",colors,".png",&expected,"",false,0,{"10.png","2.png"})) return finish();++individual;
    const fs::path uppercase=root/"uppercase";fs::create_directory(uppercase);writeImage(uppercase/"A.PNG",first);
    Eigen::Tensor<double,4> one(1,3,2,1);one.setValues({{{{1},{4}},{{2},{5}},{{3},{6}}}});
    // [個別テスト 2] DfD::Input::loadImagesFromDirectory: 先頭ドット省略と大文字拡張子。
    if(!run("個別テスト",2,"大文字とドット省略",uppercase,"PNG",&one,"",false,0,{"A.PNG"})) return finish();++individual;
    const fs::path gray=root/"gray";fs::create_directory(gray);cv::Mat grayscale(1,2,CV_8UC1);grayscale.at<unsigned char>(0,0)=0;grayscale.at<unsigned char>(0,1)=255;
    writeImage(gray/"gray.png",grayscale);Eigen::Tensor<double,4> grayExpected(1,3,1,2);grayExpected.setValues({{{{0,255}},{{0,255}},{{0,255}}}});
    // [個別テスト 3] DfD::Input::loadImagesFromDirectory: グレー画像をRGBへ拡張。
    if(!run("個別テスト",3,"グレーのRGB化",gray,"png",&grayExpected,"",false,0,{"gray.png"})) return finish();++individual;
    const fs::path alpha=root/"alpha";fs::create_directory(alpha);cv::Mat bgra(1,2,CV_8UC4);bgra.at<cv::Vec4b>(0,0)={30,20,10,0};bgra.at<cv::Vec4b>(0,1)={60,50,40,255};writeImage(alpha/"alpha.png",bgra);
    Eigen::Tensor<double,4> alphaExpected(1,3,1,2);alphaExpected.setValues({{{{10,40}},{{20,50}},{{30,60}}}});
    // [個別テスト 4] DfD::Input::loadImagesFromDirectory: アルファを除き元のRGBを保持。
    if(!run("個別テスト",4,"RGBAのアルファ除外",alpha,".png",&alphaExpected,"",false,0,{"alpha.png"})) return finish();++individual;
    const fs::path jpg=root/"jpg";fs::create_directory(jpg);writeImage(jpg/"color.jpg",cv::Mat(1,1,CV_8UC3,cv::Scalar(100,60,20)));
    Eigen::Tensor<double,4> jpegExpected(1,3,1,1);jpegExpected.setValues({{{{20}},{{60}},{{100}}}});
    // [個別テスト 5] DfD::Input::loadImagesFromDirectory: JPGのRGB値は圧縮誤差3以内で比較。
    if(!run("個別テスト",5,"JPGの読み込み",jpg,"jpg",&jpegExpected,"",false,3,{"color.jpg"})) return finish();++individual;
    // [統合テスト 1] DfD::Input::loadImagesFromDirectory→DfD::FocalStack: KCHW出力の直接接続と連結順。
    std::cout << "\n[統合テスト 1] FocalStackへ渡す軸順\n対象関数: DfD::Input::loadImagesFromDirectory・DfD::FocalStack\n概要: K,C,H,W出力の直接接続\n入力 directoryPath: " << colors << "\n入力 extension: png\n実行コード: [images,filenames]=DfD::Input::loadImagesFromDirectory(path,\"png\"); DfD::FocalStack(images,...);\n";
    const auto loaded=DfD::Input::loadImagesFromDirectory(colors.string(),"png");const auto& chw=loaded.first;
    showNames("期待ファイル名",{"10.png","2.png"});showNames("実際のファイル名",loaded.second);Eigen::VectorXd focus(2);focus<<1,2;
    const DfD::FocalStack stack(chw,0.05,focus,0.01,1);Eigen::MatrixXd expectedAll(3,4);expectedAll<<1,4,7,10,2,5,8,11,3,6,9,12;
    std::cout << "入力光学値: f=0.05、focus=[1,2]、aperture=0.01、pixelSize=1\n期待条件: img(2,3,2,1)、連結順の完全一致\n期待allImg:\n" << expectedAll << "\n実際allImg:\n" << stack.allImg << '\n';
    bool passed=loaded.second==std::vector<std::string>{"10.png","2.png"} && stack.img.dimensions()==chw.dimensions() && stack.allImg.rows()==3 && stack.allImg.cols()==4 && (stack.allImg.array()==expectedAll.array()).all() && stack.imageHeight==2 && stack.imageWidth==1;
    for(Eigen::Index k=0;k<2;++k) for(Eigen::Index c=0;c<3;++c) for(Eigen::Index y=0;y<2;++y) passed=passed && stack.img(k,c,y,0)==expected(k,c,y,0);
    std::cout << "期待出力との比較: " << (passed?"一致":"不一致") << "\n[統合テスト 1] " << (passed?"合格":"不合格") << '\n';if(!passed) return finish();++integration;
    // [異常系テスト 1] DfD::Input::loadImagesFromDirectory: ディレクトリが存在しない。
    const fs::path missing=root/"missing";
    if(!run("異常系テスト",1,"存在しないパス",missing,"png",nullptr,"画像ディレクトリを開けません: "+missing.string())) return finish();++abnormal;
    // [異常系テスト 2] DfD::Input::loadImagesFromDirectory: 通常ファイルをディレクトリとして指定。
    if(!run("異常系テスト",2,"通常ファイルのパス",colors/"10.png","png",nullptr,"画像ディレクトリを開けません: "+(colors/"10.png").string())) return finish();++abnormal;
    // [異常系テスト 3] DfD::Input::loadImagesFromDirectory: 対象画像0枚。
    const fs::path empty=root/"empty";fs::create_directory(empty);
    if(!run("異常系テスト",3,"画像0枚",empty,"png",nullptr,"指定した拡張子の画像がありません: png")) return finish();++abnormal;
    // [異常系テスト 4] DfD::Input::loadImagesFromDirectory: 拡張子だけ一致する破損ファイル。
    const fs::path broken=root/"broken";fs::create_directory(broken);{std::ofstream out(broken/"broken.png");out << "not an image";}
    if(!run("異常系テスト",4,"破損画像",broken,"png",nullptr,"画像を読み込めません: "+(broken/"broken.png").string())) return finish();++abnormal;
    // [異常系テスト 5] DfD::Input::loadImagesFromDirectory: 読み込める画像同士のサイズ違い。
    const fs::path sizes=root/"sizes";fs::create_directory(sizes);writeImage(sizes/"a.png",first);writeImage(sizes/"b.png",cv::Mat(1,1,CV_8UC3,cv::Scalar(0,0,0)));
    if(!run("異常系テスト",5,"画像サイズ不一致",sizes,"png",nullptr,"画像サイズが一致しません: "+(sizes/"b.png").string())) return finish();++abnormal;
    // [異常系テスト 6] DfD::Input::loadImagesFromDirectory: 空拡張子。
    if(!run("異常系テスト",6,"空拡張子",colors,"",nullptr,"拡張子は空にできません",true)) return finish();++abnormal;
    return finish();
}
