#include <iostream>
#include <unsupported/Eigen/CXX11/Tensor>

int main() {
    // (H, W, C) = (2, 3, 2)の配列を用意する。
    Eigen::Tensor<double, 3> input(2, 3, 2);
    input.setValues({
        {{1, 2}, {3, 4}, {5, 6}},
        {{7, 8}, {9, 10}, {11, 12}}
    });

    // 軸を(2, 0, 1)の順に並べ、(C, H, W) = (2, 2, 3)へ変換する。
    const Eigen::array<int, 3> axes = {2, 0, 1};
    Eigen::Tensor<double, 3> output = input.shuffle(axes);

    // 変換前は高さごとに、幅×チャネルの行列を表示する。
    std::cout << "変換前: (H, W, C) = (2, 3, 2)\n";
    for (Eigen::Index y = 0; y < input.dimension(0); ++y) {
        Eigen::Tensor<double, 2> matrix = input.chip(y, 0);
        std::cout << "H=" << y << "（行: W、列: C）\n"
                  << matrix << "\n\n";
    }

    // 変換後はチャネルごとに、高さ×幅の行列を表示する。
    std::cout << "変換後: (C, H, W) = (2, 2, 3)\n";
    for (Eigen::Index c = 0; c < output.dimension(0); ++c) {
        Eigen::Tensor<double, 2> matrix = output.chip(c, 0);
        std::cout << "C=" << c << "（行: H、列: W）\n"
                  << matrix << "\n\n";
    }
    return 0;
}
