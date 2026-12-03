"""実行方法: python3 このファイル.py <ビルド済み実行ファイル>。"""

import json
from pathlib import Path
import subprocess
import sys
import tempfile


def run_tests(binary):
    # 入力準備: 既知画像とJSONをdata配下に作成し、実main()へ引数として渡す。
    project = Path(__file__).resolve().parents[3]
    test_root = project / "data" / "test_results" / "evaluateDepthFromDefocusAccuracy"
    test_root.mkdir(parents=True, exist_ok=True)
    passed = {"個別テスト": 0, "統合テスト": 0, "異常系テスト": 0}
    totals = {"個別テスト": 0, "統合テスト": 1, "異常系テスト": 8}
    with tempfile.TemporaryDirectory(prefix="inputs_", dir=test_root) as temporary:
        root = Path(temporary)
        normal = root / "normal"
        normal.mkdir()
        # 2行2列の既知RGB画像。作成順と辞書順を逆にして読み込み順を確認する。
        image = b"P6\n2 2\n255\n" + bytes([255, 0, 0, 0, 255, 0, 0, 0, 255, 10, 20, 30])
        for filename in ("z.ppm", "a.ppm"):
            (normal / filename).write_bytes(image)
        params = dict(focalLength=0.0625, focusDistance=[1.0, 2.0],
                      apertureDiameter=0.125, pixelSize=0.0000152587890625)
        (normal / "params.json").write_text(json.dumps(params), encoding="utf-8")
        empty = root / "empty"
        empty.mkdir()
        no_params = root / "no_params"
        no_params.mkdir()
        (no_params / "a.ppm").write_bytes(image)
        mismatch = root / "mismatch"
        mismatch.mkdir()
        (mismatch / "a.ppm").write_bytes(image)
        (mismatch / "params.json").write_text(json.dumps(params), encoding="utf-8")
        bad_json = root / "bad_json"
        bad_json.mkdir()
        (bad_json / "a.ppm").write_bytes(image)
        (bad_json / "params.json").write_text("invalid json", encoding="utf-8")
        usage = f"使用方法: {binary} <画像ディレクトリ> <拡張子>\n"

        # [統合テスト 1] main(): 実Inputを通して画像群と全光学パラメータを取得する。
        # 期待結果: shape・全光学値・辞書順の画像と合焦距離の対応を文字列全体で比較する。
        expected_stdout = (
            "画像shape (K, C, H, W): (2, 3, 2, 2)\n"
            "焦点距離 [m]: 0.0625\n"
            "開口径 [m]: 0.125\n"
            "画素幅 [m/pixel]: 1.52587890625e-05\n"
            "画像: a.ppm, 合焦距離 [m]: 1\n"
            "画像: z.ppm, 合焦距離 [m]: 2\n"
        )
        cases = [("統合テスト", 1, "画像・光学パラメータの読み込み", [str(normal), ".PPM"],
                  (0, expected_stdout, ""))]
        # [異常系テスト 1] main(): 引数不足時に使用方法を表示する。
        cases.append(("異常系テスト", 1, "引数不足", [], (1, "", usage)))
        # [異常系テスト 2] main(): 引数過剰時に使用方法を表示する。
        cases.append(("異常系テスト", 2, "引数過剰", [str(normal), "ppm", "extra"], (1, "", usage)))
        # [異常系テスト 3] main(): 拡張子のみを空にし、既存Inputの例外を確認する。
        cases.append(("異常系テスト", 3, "空の拡張子", [str(normal), ""],
                      (1, "", "読み込みエラー: 拡張子は空にできません\n")))
        # [異常系テスト 4] main(): 存在しないディレクトリの読み込みを確認する。
        cases.append(("異常系テスト", 4, "ディレクトリなし", [str(root / "missing"), "ppm"],
                      (1, "", f"読み込みエラー: 画像ディレクトリを開けません: {root / 'missing'}\n")))
        # [異常系テスト 5] main(): 対象画像のないディレクトリを入力する。
        cases.append(("異常系テスト", 5, "対象画像なし", [str(empty), "ppm"],
                      (1, "", "読み込みエラー: 指定した拡張子の画像がありません: ppm\n")))
        # [異常系テスト 6] main(): 画像のみ存在し、params.jsonがない場合を確認する。
        cases.append(("異常系テスト", 6, "params.jsonなし", [str(no_params), "ppm"],
                      (1, "", f"読み込みエラー: 光学パラメータファイルを読み込めません: {no_params / 'params.json'}\n")))
        # [異常系テスト 7] main(): JSONの形式は正常で、合焦距離の要素数のみ不正にする。
        cases.append(("異常系テスト", 7, "画像枚数と合焦距離の要素数不一致", [str(mismatch), "ppm"],
                      (1, "", "読み込みエラー: 画像枚数と合焦距離の要素数が一致しません\n")))
        # [異常系テスト 8] main(): 不正なJSONで既存Inputの例外を確認する。
        cases.append(("異常系テスト", 8, "不正なJSON", [str(bad_json), "ppm"],
                      (1, "", f"読み込みエラー: 光学パラメータのJSONが不正です: {bad_json / 'params.json'}\n")))

        for kind, number, name, args, expected in cases:
            command = [str(binary), *args]
            print(f"[{kind} {number}] {name}", flush=True)
            print("対象関数: main()")
            print("テスト内容の概要: 実行ファイルへ引数を直接渡し、終了コードと全出力を比較する")
            print(f"入力: 引数={args!r}, 正常画像=RGB 2×2 PPM, 正常JSON={params!r}")
            print(f"実行したコード: subprocess.run({command!r}, capture_output=True, text=True)")
            print("期待条件: (終了コード, 標準出力, 標準エラー)が期待値と完全一致")
            print(f"期待出力: {expected!r}", flush=True)
            # 対象の実行: 実装の差し替えや入出力の書き換えを行わない。
            result = subprocess.run(command, capture_output=True, text=True)
            actual = (result.returncode, result.stdout, result.stderr)
            print(f"実際の出力: {actual!r}")
            # 期待結果との比較: エラー時に後続の表示処理が実行されないことも確認する。
            success = actual == expected
            print("期待出力との比較: " + ("一致" if success else "不一致"))
            print("判定: " + ("合格" if success else "不合格"), flush=True)
            if not success:
                print("最初の不合格により停止。後続ケースは未実行。")
                break
            passed[kind] += 1

    for kind in totals:
        print(f"{kind}: {passed[kind]}/{totals[kind]}件合格")
    print(f"全体: {sum(passed.values())}/{sum(totals.values())}件合格")
    return 0 if passed == totals else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("使用方法: python3 evaluateDepthFromDefocusAccuracyTest.py <実行ファイル>")
    raise SystemExit(run_tests(Path(sys.argv[1]).resolve()))
