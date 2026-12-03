#include <Eigen/Core>
#include <unsupported/Eigen/CXX11/Tensor>
#include <iostream>

int main() {
    // 入力準備: (K, H, W, C) = (2, 2, 3, 2)。各画素の2要素がチャネル値。
    Eigen::Tensor<double, 4> imagesKHWC(2, 2, 3, 2);
    imagesKHWC.setValues({
        {{{1, 2}, {3, 4}, {5, 6}},
         {{7, 8}, {9, 10}, {11, 12}}},
        {{{13, 14}, {15, 16}, {17, 18}},
         {{19, 20}, {21, 22}, {23, 24}}}
    });

    // 軸変換: 出力軸を入力のK・C・H・Wの順に並べ、Tensorへ評価して格納する。
    const Eigen::Tensor<double, 4> imagesKCHW =
        imagesKHWC.shuffle(Eigen::array<int, 4>{0, 3, 1, 2});

    // 変換前: 各画素のチャネル値を[ C=0, C=1 ]として表示する。
    std::cout << "Before (K, H, W, C): ("
              << imagesKHWC.dimension(0) << ", " << imagesKHWC.dimension(1) << ", "
              << imagesKHWC.dimension(2) << ", " << imagesKHWC.dimension(3) << ")\n";
    for (Eigen::Index k = 0; k < imagesKHWC.dimension(0); ++k) {
        std::cout << "K=" << k << '\n';
        for (Eigen::Index y = 0; y < imagesKHWC.dimension(1); ++y) {
            for (Eigen::Index x = 0; x < imagesKHWC.dimension(2); ++x) {
                if (x > 0) std::cout << ' ';
                std::cout << '[' << imagesKHWC(k, y, x, 0) << ", "
                          << imagesKHWC(k, y, x, 1) << ']';
            }
            std::cout << '\n';
        }
        std::cout << '\n';
    }

    // 変換後: K・Cごとに(H, W)行列を表示し、同じ画素位置を確認する。
    std::cout << "After (K, C, H, W): ("
              << imagesKCHW.dimension(0) << ", " << imagesKCHW.dimension(1) << ", "
              << imagesKCHW.dimension(2) << ", " << imagesKCHW.dimension(3) << ")\n";
    for (Eigen::Index k = 0; k < imagesKCHW.dimension(0); ++k) {
        for (Eigen::Index c = 0; c < imagesKCHW.dimension(1); ++c) {
            Eigen::MatrixXd channelImage(imagesKCHW.dimension(2), imagesKCHW.dimension(3));
            for (Eigen::Index y = 0; y < imagesKCHW.dimension(2); ++y) {
                for (Eigen::Index x = 0; x < imagesKCHW.dimension(3); ++x) {
                    channelImage(y, x) = imagesKCHW(k, c, y, x);
                }
            }
            std::cout << "K=" << k << ", C=" << c << '\n'
                      << channelImage << "\n\n";
        }
    }
    return 0;
}
