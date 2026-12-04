#include "depthFromDefocus.hpp"
#include <cmath>
#include <iostream>
#include <type_traits>

int main() {
    int passed = 0;
    try {
        // [個別テスト 1] DfD::FocalStack: 既知の画像と全光学値の保持を確認する。
        Eigen::Tensor<double, 4> images(2, 3, 1, 2);
        for (int k = 0; k < 2; ++k)
            for (int c = 0; c < 3; ++c)
                for (int x = 0; x < 2; ++x) images(k, c, 0, x) = 1 + k * 6 + c * 2 + x;
        Eigen::VectorXd focus(2);
        focus << 1.0, 2.0;
        Eigen::MatrixXd expected(3, 4);
        expected << 1, 2, 7, 8, 3, 4, 9, 10, 5, 6, 11, 12;
        std::cout << "[個別テスト 1] 画像と光学値の保持\n対象クラス: DfD::FocalStack\n"
                  << "テスト内容の概要: (2,3,1,2)画像の格納・連結順と光学値を確認する\n"
                  << "入力: 画像=[[[[1,2]],[[3,4]],[[5,6]]],[[[7,8]],[[9,10]],[[11,12]]]], f=0.05, focus=[1,2], aperture=0.01, pixel=1\n"
                  << "実行したコード: DfD::FocalStack(images, 0.05, focus, 0.01, 1.0)\n"
                  << "期待条件: 入力画像と全光学値を変更せず保持する\n期待出力: allImg=\n" << expected
                  << "\n光学値=[0.05,1,2,0.01,1], H=1, W=2, 画像一致=true\n";
        const DfD::FocalStack stack(images, 0.05, focus, 0.01, 1.0);
        bool same = stack.img.dimensions() == images.dimensions();
        for (Eigen::Index i = 0; i < images.size(); ++i) same = same && stack.img.data()[i] == images.data()[i];
        const bool first = same && stack.allImg.rows() == 3 && stack.allImg.cols() == 4 &&
            (stack.allImg.array() == expected.array()).all() && stack.focusDistance == focus &&
            stack.focalLength == 0.05 && stack.apertureDiameter == 0.01 && stack.pixelSize == 1.0 &&
            stack.imageHeight == 1 && stack.imageWidth == 2;
        std::cout << "実際の出力: allImg=\n" << stack.allImg << "\n光学値=[" << stack.focalLength << ','
                  << stack.focusDistance(0) << ',' << stack.focusDistance(1) << ',' << stack.apertureDiameter
                  << ',' << stack.pixelSize << "], H=" << stack.imageHeight << ", W=" << stack.imageWidth
                  << ", 画像一致=" << std::boolalpha << same << '\n';
        std::cout << "期待出力との比較: " << (first ? "一致" : "不一致") << "\n判定: " << (first ? "合格" : "不合格") << '\n';
        if (!first) throw std::runtime_error("個別テスト1が不合格。後続は未実行");
        ++passed;

        // [個別テスト 2] DfD::depthFromDefocus: 実関数に2×2画像を直接渡す。
        Eigen::Tensor<double, 4> image(1, 3, 2, 2);
        for (int c = 0; c < 3; ++c)
            for (int y = 0; y < 2; ++y)
                for (int x = 0; x < 2; ++x) image(0, c, y, x) = 1 + c * 4 + y * 2 + x;
        Eigen::VectorXd oneFocus(1);
        oneFocus << 1.0;
        const DfD::FocalStack input(image, 0.05, oneFocus, 0.01, 1.0);
        const auto before = input;
        std::cout << "[個別テスト 2] 実深度推定の出力契約\n対象関数: DfD::depthFromDefocus\n"
                  << "テスト内容の概要: 戻り値の型・shape・有限値と入力保持を確認する\n"
                  << "入力: 画像=[[[[1,2],[3,4]],[[5,6],[7,8]],[[9,10],[11,12]]]], f=0.05, focus=[1], aperture=0.01, pixel=1\n"
                  << "実行したコード: DfD::depthFromDefocus(input)\n"
                  << "期待条件: 深度・AIFの順、shapeと入力保持が契約に一致する\n"
                  << "期待出力: 型一致=true, depthShape=[2,2], AIFShape=[3,2,2], 有限正深度=true, AIF値域=true, 入力保持=true\n";
        const auto result = DfD::depthFromDefocus(input);
        const auto& depth = result.first;
        const auto& aif = result.second;
        const bool types = std::is_same_v<std::decay_t<decltype(result)>, std::pair<Eigen::MatrixXd, Eigen::Tensor<double, 3>>>;
        const bool depthValid = depth.allFinite() && (depth.array() > 0).all();
        bool aifValid = true;
        for (Eigen::Index i = 0; i < aif.size(); ++i)
            aifValid = aifValid && std::isfinite(aif.data()[i]) && aif.data()[i] >= 0 && aif.data()[i] <= 255;
        bool retained = input.img.dimensions() == before.img.dimensions() && input.allImg == before.allImg &&
            input.focusDistance == before.focusDistance && input.focalLength == before.focalLength &&
            input.apertureDiameter == before.apertureDiameter && input.pixelSize == before.pixelSize &&
            input.imageHeight == before.imageHeight && input.imageWidth == before.imageWidth;
        for (Eigen::Index i = 0; i < image.size(); ++i)
            retained = retained && input.img.data()[i] == before.img.data()[i] && image.data()[i] == before.img.data()[i];
        const bool second = types && depth.rows() == 2 && depth.cols() == 2 && aif.dimension(0) == 3 &&
            aif.dimension(1) == 2 && aif.dimension(2) == 2 && depthValid && aifValid && retained;
        std::cout << "実際の出力: 型一致=" << types << ", depthShape=[" << depth.rows() << ',' << depth.cols()
                  << "], AIFShape=[" << aif.dimension(0) << ',' << aif.dimension(1) << ',' << aif.dimension(2)
                  << "], 有限正深度=" << depthValid << ", AIF値域=" << aifValid << ", 入力保持=" << retained << '\n'
                  << "期待出力との比較: " << (second ? "一致" : "不一致") << "\n判定: " << (second ? "合格" : "不合格") << '\n';
        if (!second) throw std::runtime_error("個別テスト2が不合格");
        ++passed;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
    }
    std::cout << "個別テスト: " << passed << "/2件合格\n統合テスト: 0/0件合格\n異常系テスト: 0/0件合格\n全体: " << passed << "/2件合格\n";
    return passed == 2 ? 0 : 1;
}
