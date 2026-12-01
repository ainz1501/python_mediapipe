#include "depthFromDefocus.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <type_traits>

namespace {
using ImageStack = Eigen::Tensor<double, 4>;

// 入力表示専用。画像・チャネルごとの行列として全要素を表示する。
void printInputs(const ImageStack& img, double focalLength,
                 const Eigen::VectorXd& focusDistance, double apertureDiameter, double pixelSize) {
    std::cout << "入力 img: Eigen::Tensor<double,4>、shape=("
              << img.dimension(0) << ',' << img.dimension(1) << ','
              << img.dimension(2) << ',' << img.dimension(3) << ")\n";
    for (Eigen::Index k = 0; k < img.dimension(0); ++k) {
        Eigen::Tensor<double, 3> image = img.chip(k, 0);
        for (Eigen::Index c = 0; c < img.dimension(1); ++c) {
            Eigen::Tensor<double, 2> matrix = image.chip(c, 0);
            std::cout << "K=" << k << ", C=" << c << '\n' << matrix << '\n';
        }
    }
    std::cout << "入力 focalLength(double,m): " << focalLength
              << "\n入力 focusDistance(Eigen::VectorXd,m):\n" << focusDistance
              << "\n入力 apertureDiameter(double,m): " << apertureDiameter
              << "\n入力 pixelSize(double,m/pixel): " << pixelSize << '\n';
}

// 比較専用。行列の値とshapeを完全一致で確認する。
bool compare(const char* label, const Eigen::MatrixXd& actual, const Eigen::MatrixXd& expected) {
    const bool passed = actual.rows() == expected.rows() && actual.cols() == expected.cols() &&
                        (actual.array() == expected.array()).all();
    std::cout << label << "\n期待条件: shapeと全要素が完全一致\n期待出力:\n" << expected
              << "\n実際の出力:\n" << actual << '\n'
              << (passed ? "一致、合格\n" : "不一致、不合格\n");
    return passed;
}

bool sameImages(const ImageStack& a, const ImageStack& b) {
    if (a.dimensions() != b.dimensions()) return false;
    for (Eigen::Index i = 0; i < a.size(); ++i) {
        if (a.data()[i] != b.data()[i]) return false;
    }
    return true;
}
}  // namespace

int main() {
    std::cout << std::setprecision(17);
    const double focalLength = 0.05;
    const double apertureDiameter = 0.01;
    const double pixelSize = 0.000005;
    Eigen::VectorXd focusDistance(2); focusDistance << 1.0, 2.0;
    int individualPassed = 0;
    int integrationPassed = 0;
    auto finish = [&]() {
        std::cout << "個別テスト: " << individualPassed << "/2件合格\n"
                  << "統合テスト: " << integrationPassed << "/1件合格\n"
                  << "異常系テスト: 0/0件合格（入力チェック省略の指定）\n"
                  << "全体: " << individualPassed + integrationPassed << "/3件合格\n";
        if (individualPassed + integrationPassed < 3) {
            std::cout << "最初の不合格で停止。後続ケースは未実行。\n";
        }
        return individualPassed == 2 && integrationPassed == 1 ? 0 : 1;
    };

    // [個別テスト 1] DfD::FocalStack::getFlattenedImage: 2×2×2の各画像を行優先へ変形。
    // 入力準備: 各画像・チャネルの位置が区別できる固定値を使う。
    ImageStack images(2, 2, 2, 2);
    images.setValues({{{{1,2},{3,4}},{{5,6},{7,8}}},
                      {{{9,10},{11,12}},{{13,14},{15,16}}}});
    std::cout << "[個別テスト 1] 行優先の平坦化\n対象: DfD::FocalStack::getFlattenedImage\n"
              << "概要: 先頭と末尾の画像を(C,HW)へ変形し、入力保持を確認\n";
    printInputs(images, focalLength, focusDistance, apertureDiameter, pixelSize);
    DfD::FocalStack stack(images, focalLength, focusDistance, apertureDiameter, pixelSize);
    std::cout << "入力 imageIndex: 0、1\n実行したコード: stack.getFlattenedImage(0); stack.getFlattenedImage(1);\n";
    const Eigen::MatrixXd first = stack.getFlattenedImage(0);
    const Eigen::MatrixXd last = stack.getFlattenedImage(1);
    Eigen::MatrixXd expectedFirst(2, 4), expectedLast(2, 4);
    expectedFirst << 1,2,3,4,5,6,7,8;
    expectedLast << 9,10,11,12,13,14,15,16;
    bool passed = compare("先頭画像", first, expectedFirst);
    passed = compare("末尾画像", last, expectedLast) && passed;
    const bool retained = sameImages(stack.img, images);
    std::cout << "期待: img保持=true、実際: " << std::boolalpha << retained << '\n';
    if (!passed || !retained) return finish();
    ++individualPassed;

    // [個別テスト 2] DfD::FocalStack::makeAllImage: 2枚の3チャネル画像を画像順に連結。
    // 入力準備と既知出力は仕様固有の(3,8)を使用する。
    ImageStack colorImages(2, 3, 2, 2);
    colorImages.setValues({{{{1,2},{3,4}},{{5,6},{7,8}},{{9,10},{11,12}}},
                           {{{13,14},{15,16}},{{17,18},{19,20}},{{21,22},{23,24}}}});
    std::cout << "\n[個別テスト 2] 全画像の連結\n対象: DfD::FocalStack::makeAllImage\n"
              << "概要: チャネルを保持して画像順に右へ連結\n";
    printInputs(colorImages, focalLength, focusDistance, apertureDiameter, pixelSize);
    DfD::FocalStack colorStack(colorImages, focalLength, focusDistance, apertureDiameter, pixelSize);
    std::cout << "実行したコード: colorStack.makeAllImage();\n";
    const Eigen::MatrixXd all = colorStack.makeAllImage();
    Eigen::MatrixXd expectedAll(3, 8);
    expectedAll << 1,2,3,4,13,14,15,16,5,6,7,8,17,18,19,20,9,10,11,12,21,22,23,24;
    passed = compare("連結画像", all, expectedAll);
    const bool independent = all.data() != colorStack.img.data() && all.data() != colorStack.allImg.data();
    std::cout << "期待: 独立した返却行列=true、実際: " << independent << '\n';
    if (!passed || !independent || !sameImages(colorStack.img, colorImages)) return finish();
    ++individualPassed;

    // [統合テスト 1] DfD::FocalStack: 長方形画像から構築し、全プロパティと自動生成を確認。
    ImageStack rectangularImages(2, 1, 2, 3);
    rectangularImages.setValues({{{{0,1,2},{3,4,5}}},{{{250,251,252},{253,254,255}}}});
    std::cout << "\n[統合テスト 1] 長方形画像からの初期化\n対象: DfD::FocalStack\n"
              << "概要: 全入力保存、高さ・幅の導出、allImg生成を確認\n";
    printInputs(rectangularImages, focalLength, focusDistance, apertureDiameter, pixelSize);
    std::cout << "実行したコード: DfD::FocalStack rectangularStack(rectangularImages, focalLength, focusDistance, apertureDiameter, pixelSize);\n";
    DfD::FocalStack rectangularStack(rectangularImages, focalLength, focusDistance, apertureDiameter, pixelSize);
    static_assert(std::is_same_v<decltype(rectangularStack.img), ImageStack>);
    static_assert(std::is_same_v<decltype(rectangularStack.allImg), Eigen::MatrixXd>);
    Eigen::MatrixXd expectedRectangular(1, 12);
    expectedRectangular << 0,1,2,3,4,5,250,251,252,253,254,255;
    passed = compare("自動生成されたallImg", rectangularStack.allImg, expectedRectangular);
    passed = compare("focusDistance", rectangularStack.focusDistance, focusDistance) && passed;
    const bool properties =
        sameImages(rectangularStack.img, rectangularImages) &&
        std::abs(rectangularStack.focalLength - focalLength) <= 1e-4 &&
        std::abs(rectangularStack.apertureDiameter - apertureDiameter) <= 1e-4 &&
        std::abs(rectangularStack.pixelSize - pixelSize) <= 1e-4 &&
        rectangularStack.imageHeight == 2 && rectangularStack.imageWidth == 3 &&
        rectangularStack.img.data() != rectangularImages.data() &&
        rectangularStack.focusDistance.data() != focusDistance.data();
    std::cout << "期待: img一致、focalLength=" << focalLength << ", apertureDiameter=" << apertureDiameter
              << ", pixelSize=" << pixelSize << ", 高さ2、幅3、画像と合焦距離は独立コピー\n"
              << "実際: img一致=" << sameImages(rectangularStack.img, rectangularImages)
              << ", focalLength=" << rectangularStack.focalLength
              << ", apertureDiameter=" << rectangularStack.apertureDiameter
              << ", pixelSize=" << rectangularStack.pixelSize
              << ", 高さ=" << rectangularStack.imageHeight << ", 幅=" << rectangularStack.imageWidth << '\n';
    std::cout << "[統合テスト 1] " << (passed && properties ? "一致、合格" : "不一致、不合格") << '\n';
    if (passed && properties) ++integrationPassed;
    return finish();
}
