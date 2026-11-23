#include <iostream>
#include <unsupported/Eigen/CXX11/Tensor>

int main() {
    // RowMajor形式で、(C, H*W) = (2, 6)の入力行列を用意する。
    Eigen::Tensor<double, 2, Eigen::RowMajor> input(2, 6);
    input.setValues({
        {1, 2, 3, 4, 5, 6},
        {7, 8, 9, 10, 11, 12}
    });

    // 元の高さと幅を指定し、(C, H, W) = (2, 2, 3)へreshapeする。
    // H*WだけからHとWは特定できないため、呼び出し側で保持しておく。
    constexpr Eigen::Index imageHeight = 2;
    constexpr Eigen::Index imageWidth = 3;
    const Eigen::array<Eigen::Index, 3> shape = {
        input.dimension(0), imageHeight, imageWidth
    };
    Eigen::Tensor<double, 3, Eigen::RowMajor> output = input.reshape(shape);

    // 変換前は各行をチャネルとする行列を表示する。
    std::cout << "変換前: (C, H*W) = (2, 6)\n"
              << input << "\n\n";

    // 変換後はチャネルごとに、高さ×幅の行列を表示する。
    std::cout << "変換後: (C, H, W) = (" << output.dimension(0)
              << ", " << output.dimension(1)
              << ", " << output.dimension(2) << ")\n";
    for (Eigen::Index c = 0; c < output.dimension(0); ++c) {
        Eigen::Tensor<double, 2, Eigen::RowMajor> matrix = output.chip(c, 0);
        std::cout << "C=" << c << "（行: H、列: W）\n"
                  << matrix << "\n\n";
    }

    return 0;
}
