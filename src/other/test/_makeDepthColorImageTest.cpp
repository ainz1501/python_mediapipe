#include "depthFromDefocus.hpp"

#include <array>
#include <iostream>
#include <limits>
#include <string>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <vector>

namespace {
using Image = Eigen::Tensor<std::uint8_t, 3>;
using Result = std::tuple<Image, Eigen::MatrixXi, Image>;

// 表示用: uint8を文字として出力せず、RGB/BGRともチャネル優先の整数配列で表示する。
void showImage(const char* name, const Image& image) {
    std::cout << name << " shape=(" << image.dimension(0) << ','
              << image.dimension(1) << ',' << image.dimension(2) << ")\n";
    for (Eigen::Index c = 0; c < image.dimension(0); ++c) {
        std::cout << "チャネル " << c << ": [";
        for (Eigen::Index y = 0; y < image.dimension(1); ++y) {
            if (y) std::cout << ", ";
            std::cout << '[';
            for (Eigen::Index x = 0; x < image.dimension(2); ++x)
                std::cout << (x ? ", " : "") << static_cast<int>(image(c,y,x));
            std::cout << ']';
        }
        std::cout << "]\n";
    }
}

// 通常の期待値準備・比較用補助関数。対象実装とその入力・戻り値を差し替えない。
bool normal(int number, const char* name, const Eigen::MatrixXd& depth,
            double nearDepth, double farDepth, const Eigen::MatrixXi& expectedIndices,
            const std::vector<std::array<int,3>>& expectedPixels) {
    const Eigen::MatrixXd before = depth;
    const Eigen::Index height = depth.rows(), width = depth.cols();
    // 入力準備: 固定の既知RGB値から、比較用のCHW期待画像を用意する。
    Image expectedRGB(3,height,width), expectedBGR(3,height,width);
    for (Eigen::Index y = 0; y < height; ++y)
        for (Eigen::Index x = 0; x < width; ++x)
            for (int c = 0; c < 3; ++c) {
                const auto& pixel = expectedPixels[static_cast<std::size_t>(y*width+x)];
                expectedRGB(c,y,x) = static_cast<std::uint8_t>(pixel[c]);
                expectedBGR(c,y,x) = static_cast<std::uint8_t>(pixel[2-c]);
            }
    std::cout << "\n[個別テスト " << number << "] " << name
              << "\n対象関数: dfd::Output::_makeDepthColorImage()"
              << "\nテスト内容の概要: " << name
              << "\n入力 depthMap:\n" << depth
              << "\n入力 nearDepth=" << nearDepth << ", farDepth=" << farDepth
              << "\n実行したコード: const auto [rgb, indices, bgr] = dfd::Output::_makeDepthColorImage(depth, nearDepth, farDepth);"
              << "\n期待条件: tuple3要素の型・shape、全整数値の完全一致、RGB/BGR対応、入力不変、所有データ"
              << "\n期待出力 colorIndexMatrix:\n" << expectedIndices << '\n';
    showImage("期待出力 RGB",expectedRGB);
    showImage("期待出力 BGR",expectedBGR);
    bool passed = false;
    try {
        // 対象の実行: 実関数へ入力を直接渡し、全戻り値をそのまま比較する。
        const auto result = dfd::Output::_makeDepthColorImage(depth, nearDepth, farDepth);
        static_assert(std::is_same_v<std::remove_cv_t<decltype(result)>, Result>);
        const auto& [rgb, indices, bgr] = result;
        std::cout << "実際の出力 colorIndexMatrix:\n" << indices << '\n';
        showImage("実際の出力 RGB",rgb);
        showImage("実際の出力 BGR",bgr);
        // 期待結果と不変条件: shapeを確認してから全要素を比較する。
        passed = rgb.dimensions() == expectedRGB.dimensions()
              && bgr.dimensions() == expectedBGR.dimensions()
              && indices.rows() == height && indices.cols() == width
              && (indices.array() == expectedIndices.array()).all()
              && (depth.array() == before.array()).all()
              && rgb.data() != bgr.data();
        if (passed)
            for (Eigen::Index y = 0; y < height; ++y)
                for (Eigen::Index x = 0; x < width; ++x) {
                    passed = passed && indices(y,x) >= 0 && indices(y,x) <= 255;
                    for (int c = 0; c < 3; ++c)
                        passed = passed && rgb(c,y,x) == expectedRGB(c,y,x)
                            && bgr(c,y,x) == expectedBGR(c,y,x)
                            && rgb(c,y,x) == bgr(2-c,y,x);
                }
    } catch (const std::exception& error) {
        std::cout << "実際の出力: 想定外例外: " << error.what() << '\n';
    }
    std::cout << "期待出力との比較: " << (passed ? "一致" : "不一致")
              << "\n判定: " << (passed ? "合格" : "不合格") << '\n';
    return passed;
}

// 異常系の表示・比較用補助関数。例外型と仕様の日本語メッセージを直接比較する。
bool abnormal(int number, const char* name, const Eigen::MatrixXd& depth,
              double nearDepth, double farDepth, const char* expected) {
    std::cout << "\n[異常系テスト " << number << "] " << name
              << "\n対象関数: dfd::Output::_makeDepthColorImage()"
              << "\nテスト内容の概要: 1項目のみ不正な入力の例外を確認する"
              << "\n入力 depthMap shape=(" << depth.rows() << ',' << depth.cols() << "):\n" << depth
              << "\n入力 nearDepth=" << nearDepth << ", farDepth=" << farDepth
              << "\n実行したコード: dfd::Output::_makeDepthColorImage(depth, nearDepth, farDepth);"
              << "\n期待条件: std::invalid_argumentと日本語メッセージの一致"
              << "\n期待出力: std::invalid_argument: " << expected << '\n';
    bool passed = false;
    try {
        // 対象の実行: 実関数へ異常入力を直接渡す。
        const auto result = dfd::Output::_makeDepthColorImage(depth, nearDepth, farDepth);
        (void)result;
        std::cout << "実際の出力: 例外なし\n";
    } catch (const std::invalid_argument& error) {
        std::cout << "実際の出力: std::invalid_argument: " << error.what() << '\n';
        passed = std::string(error.what()) == expected;
    } catch (const std::exception& error) {
        std::cout << "実際の出力: 想定外例外: " << error.what() << '\n';
    }
    std::cout << "期待出力との比較: " << (passed ? "一致" : "不一致")
              << "\n判定: " << (passed ? "合格" : "不合格") << '\n';
    return passed;
}
} // namespace

int main() {
    int individual = 0, invalid = 0;
    constexpr int individualTotal = 4, invalidTotal = 19;
    const auto finish = [&]() {
        std::cout << "\n個別テスト: " << individual << '/' << individualTotal << "件合格"
                  << "\n統合テスト: 0/0件合格（保存主関数は未実装）"
                  << "\n異常系テスト: " << invalid << '/' << invalidTotal << "件合格"
                  << "\n全体: " << individual+invalid << '/' << individualTotal+invalidTotal << "件合格\n"
                  << "未検証: 実入力で再現できないOpenCV内部例外の変換。\n";
        if (individual+invalid != individualTotal+invalidTotal)
            std::cout << "最初の不合格で停止。後続ケースは未実行。\n";
        return individual == individualTotal && invalid == invalidTotal ? 0 : 1;
    };
    Eigen::MatrixXd depth(1,3);
    Eigen::MatrixXi indices(1,3);
    // [個別テスト 1] _makeDepthColorImage: 近端・中間・遠端の全戻り値を固定期待値と比較する。
    depth << 1,2,3; indices << 255,128,0;
    if (!normal(1,"近端・中間・遠端の3要素返却",depth,1,3,indices,
                {{122,4,3},{164,252,60},{48,18,59}})) return finish();
    ++individual;
    // [個別テスト 2] _makeDepthColorImage: 表示範囲外の正の深度を端の色に制限する。
    depth.resize(1,2); depth << 0.5,4;
    indices.resize(1,2); indices << 255,0;
    if (!normal(2,"表示範囲外のクランプ",depth,1,3,indices,
                {{122,4,3},{48,18,59}})) return finish();
    ++individual;
    // [個別テスト 3] _makeDepthColorImage: 2×2配置・RGB/BGR順を全画素で確認する。
    depth.resize(2,2); depth << 1,3,3,1;
    indices.resize(2,2); indices << 255,0,0,255;
    if (!normal(3,"2次元の画素位置保持",depth,1,3,indices,
                {{122,4,3},{48,18,59},{48,18,59},{122,4,3}})) return finish();
    ++individual;
    // [個別テスト 4] _makeDepthColorImage: .25・.5・.75の四捨五入を既知行列と比較する。
    depth.resize(1,3); depth << 1.5,2,2.5;
    indices.resize(1,3); indices << 191,128,64;
    if (!normal(4,"色インデックスの四捨五入",depth,1,3,indices,
                {{251,129,34},{164,252,60},{40,188,235}})) return finish();
    ++individual;

    const char* shapeMessage = "深度マップの高さと幅は1以上にしてください";
    const char* depthMessage = "深度マップは正の有限値にしてください";
    const char* rangeMessage = "表示範囲は0より大きい有限値でnearDepthよりfarDepthを大きくしてください";
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    // [異常系テスト 1] _makeDepthColorImage: 高さ0。
    if (!abnormal(1,"高さ0",Eigen::MatrixXd(0,1),1,3,shapeMessage)) return finish();
    ++invalid;
    // [異常系テスト 2] _makeDepthColorImage: 幅0。
    if (!abnormal(2,"幅0",Eigen::MatrixXd(1,0),1,3,shapeMessage)) return finish();
    ++invalid;
    Eigen::MatrixXd valid(1,1); valid << 2;
    // [異常系テスト 3] _makeDepthColorImage: 深度が0。
    if (!abnormal(3,"深度が0",Eigen::MatrixXd::Constant(1,1,0),1,3,depthMessage)) return finish();
    ++invalid;
    // [異常系テスト 4] _makeDepthColorImage: 深度が負値。
    if (!abnormal(4,"深度が負値",Eigen::MatrixXd::Constant(1,1,-1),1,3,depthMessage)) return finish();
    ++invalid;
    // [異常系テスト 5] _makeDepthColorImage: 深度がNaN。
    if (!abnormal(5,"深度がNaN",Eigen::MatrixXd::Constant(1,1,nan),1,3,depthMessage)) return finish();
    ++invalid;
    // [異常系テスト 6] _makeDepthColorImage: 深度が正の無限大。
    if (!abnormal(6,"深度が正の無限大",Eigen::MatrixXd::Constant(1,1,inf),1,3,depthMessage)) return finish();
    ++invalid;
    // [異常系テスト 7] _makeDepthColorImage: 深度が負の無限大。
    if (!abnormal(7,"深度が負の無限大",Eigen::MatrixXd::Constant(1,1,-inf),1,3,depthMessage)) return finish();
    ++invalid;
    // [異常系テスト 8] _makeDepthColorImage: nearDepthが0。
    if (!abnormal(8,"nearDepthが0",valid,0,3,rangeMessage)) return finish();
    ++invalid;
    // [異常系テスト 9] _makeDepthColorImage: nearDepthが負値。
    if (!abnormal(9,"nearDepthが負値",valid,-1,3,rangeMessage)) return finish();
    ++invalid;
    // [異常系テスト 10] _makeDepthColorImage: nearDepthがNaN。
    if (!abnormal(10,"nearDepthがNaN",valid,nan,3,rangeMessage)) return finish();
    ++invalid;
    // [異常系テスト 11] _makeDepthColorImage: nearDepthが正の無限大。
    if (!abnormal(11,"nearDepthが正の無限大",valid,inf,3,rangeMessage)) return finish();
    ++invalid;
    // [異常系テスト 12] _makeDepthColorImage: nearDepthが負の無限大。
    if (!abnormal(12,"nearDepthが負の無限大",valid,-inf,3,rangeMessage)) return finish();
    ++invalid;
    // [異常系テスト 13] _makeDepthColorImage: farDepthが0。
    if (!abnormal(13,"farDepthが0",valid,1,0,rangeMessage)) return finish();
    ++invalid;
    // [異常系テスト 14] _makeDepthColorImage: farDepthが負値。
    if (!abnormal(14,"farDepthが負値",valid,1,-1,rangeMessage)) return finish();
    ++invalid;
    // [異常系テスト 15] _makeDepthColorImage: farDepthがNaN。
    if (!abnormal(15,"farDepthがNaN",valid,1,nan,rangeMessage)) return finish();
    ++invalid;
    // [異常系テスト 16] _makeDepthColorImage: farDepthが正の無限大。
    if (!abnormal(16,"farDepthが正の無限大",valid,1,inf,rangeMessage)) return finish();
    ++invalid;
    // [異常系テスト 17] _makeDepthColorImage: farDepthが負の無限大。
    if (!abnormal(17,"farDepthが負の無限大",valid,1,-inf,rangeMessage)) return finish();
    ++invalid;
    // [異常系テスト 18] _makeDepthColorImage: 近端と遠端が同値。
    if (!abnormal(18,"nearDepthとfarDepthが同値",valid,1,1,rangeMessage)) return finish();
    ++invalid;
    // [異常系テスト 19] _makeDepthColorImage: 近端と遠端が逆転。
    if (!abnormal(19,"nearDepthとfarDepthが逆転",valid,3,1,rangeMessage)) return finish();
    ++invalid;
    return finish();
}
