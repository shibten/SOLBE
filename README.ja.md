<img src="icon.png" width="128" alt="SOLBE のアイコン">

# SOLBE

[English](README.md)

Simulated Optics, Lens Bokeh & Emulsion

スマートフォンの写真に大口径レンズのボケを乗せ、フィルムで撮って印画紙に焼いた色と粒を計算する iOS アプリです。

フィルム処理は [spektrafilm](https://github.com/andreavolpato/spektrafilm) の Swift / Metal 移植をベースに、粒状とスキャナーを作り替えています。フィルム処理だけなら IPA 単体で動きます。ボケ機能には追加のファイルが 4 つ必要です。

## 追加ファイル

アプリで写真を 1 枚読み込んでからレンズ画面を開き、「ファイル」から取り込みます。ボケ付きで書き出すには次の 4 つがすべて必要です。

- `lenspacks_hc3.aar`（Releases で配布）: Hasselblad HC 50 II・80・150 のレンズデータ
- `lama_w1.aar`（Releases で配布）: 書き出し時の背景補完に使う LaMa モデル
- `depthpro2-s_w1.aar`（非配布・非商用の研究目的限定）: 512 px プレビュー用の Depth Pro 2 S
- `depthpro2-h_t2_w8.aar`（非配布・非商用の研究目的限定）: 2048／2560 px 書き出し用の Depth Pro 2 H+

Depth Pro 2 は Colab で `.aar` まで作成でき、Mac は不要です。手順は [ARCHIVES.ja.md](ARCHIVES.ja.md) にまとめています。

任意の目標レンズの設計データから自作レンズの `.aar` を作り、付属の Hasselblad HC 3 本に追加することもできます。手順は [ARCHIVES.ja.md の「自作レンズ」](ARCHIVES.ja.md#自作レンズ)を見てください。

## 入力

[Adobe Project Indigo](https://research.adobe.com/articles/indigo/indigo.html) の DNG が一番向いています。

- マルチフレーム合成かつ、デモザイク前の Bayer RAW のまま保存される
- 暗めに撮った複数枚を重ねるので、シングル DNG より白飛びしにくい。入力が白飛びしていると、ネガのハイライトは再現しにくい

ProRAW や通常の DNG、HEIC、JPEG、PNG、TIFF も開けます。

## 処理

### 現像

RAW は Apple の `CIRAWFilter` でリニア RGB として読み込みます。デジタルのシャープ処理に粒が乗らないよう、`sharpnessAmount` と `detailAmount` は 0 にしています。

### ボケ

フィルムに感光させる前のリニア光でボケを計算するため、ボケの上にも粒が乗ります。

Depth Pro 2 で距離マップを作り、タップした合焦位置と F 値から各画素の錯乱円（CoC）を決めます。PSF は目標レンズに対応する特許設計を 7 波長（440–670 nm）・8 像高で光線追跡し、事前計算しています。特許に載っていない縮尺、各レンズ面の有効径、絞り位置などは公表仕様や周辺光量データから推定しています。

1. 深度マップを写真の輪郭に合わせて整え、画素ごとの CoC を算出します。入力レンズで既に付いたボケは、半径の 2 乗の差で差し引きます。
2. 前景の後ろに隠れた背景を LaMa で補完します。前景の輪郭のすぐ外側の帯は前景の色が混ざっているため、補完の材料から外します。
3. 輪郭の画素で混ざっている前景と背景の色を分けます。
4. CoC の大きさごとの層に分け、各画素の光を PSF の形に広げます。ピント面より奥の層では玉ボケを描き直します。
5. 背景は奥から手前へ、前景は手前から奥へ別々に合成し、最後に前景を背景に重ねます。
6. 周辺減光とガラスの色、レンズ内の反射によるベーリンググレアを加えます。

### フィルム

1. Hanatos 2025 や Mallett 2019 の分光アップサンプリングで RGB からスペクトルを近似し、各層の分光感度を掛けて感光量にします。
2. 乳剤内の光散乱と、ベース面で反射する多段ハレーションを足します。
3. 特性曲線で色素濃度に変換します。DIR カプラーの現像抑制は、同じ層、ほかの層、周囲への拡散を計算します。
4. フィルム面に色素の雲を一つずつ置き、画素ごとに積分して粒を作ります。プレビューはガウス近似です。粒状度はデータシートの 48 µm RMS に合わせ、RMS 非公表の Kodak スチル用ネガは Print Grain Index（PGI）や増感シフトから推定しています。

### プリントとスキャン

ネガは印画紙へのプリントが既定で、直接スキャンにも切り替えられます。リバーサルは直接スキャンだけです。

プリントでは、オレンジベース込みのネガに引き伸ばし機の光を通し、印画紙の分光感度と特性曲線でもう一度感光・現像を計算します。

直接スキャンでは、Noritsu HS-1800、Fujifilm SP-3000、Hasselblad Flextight X5、ドラムスキャナーから選べます。特性は公表仕様と作例から推定しています。

ネガの直接スキャンでは、反転に銘柄・スキャナー機種・色ごとのガンマを使い、明るさによる灰の色ずれを抑えています。値は各銘柄の特性曲線と染料のデータで標準現像した灰を、各機種の分光帯域で読んだときの傾きから赤・緑・青ごとに求めており、スキャナータブで調整できます。

SP-3000 と HS-1800 でカラーネガを直接スキャンするときは、線形と対数の 2 段で 3 色を混ぜる変換を掛け、写真店のラボスキャンに近い色へ寄せています。係数は公開されているラボスキャンの作例と色票が写ったスキャンから昼の屋外の写真を優先して推定したもので、すべてのカラーネガと両機種で共通です。灰は無色のまま明るさと階調は保たれ、Flextight X5、ドラムスキャナー、リバーサル、白黒、印画紙へのプリントには掛かりません。

リバーサルの直接スキャンでは、実機の ICC プロファイルに当たる機種別の固定色補正で、透過光を目視に近い色へ整えます。係数は Ektachrome 100 の染料データから算出し、全銘柄で共通です。

## インストール

iOS 26 以上の iPhone で動きます。ボケ機能は、GPU に Neural Accelerator があり、メモリが 12 GB 以上の機種（iPhone 17 Pro、iPhone Air など）向けです。動作確認は iPhone 17 Pro だけで行っています。書き出し中に落ちる場合は、書き出し画面で「メモリ保護（解像度上限）」をオンにしてください。

IPA と配布できるアーカイブは [Releases](https://github.com/shibten/SOLBE/releases) に置いてあります。IPA は [AltStore](https://altstore.io/)、[SideStore](https://sidestore.io/)、[iloader](https://iloader.app/) などのツールを使い、自分の Apple ID（無料可）で署名し直してサイドロードします。

サイドロード時の注意点:

- SideStore 0.7.0 と無料の Apple ID で入れると Increased Memory Limit が外れ、メモリ上限が約 3.3 GB になって書き出し中に落ちることがあります。同じ IPA を iloader で入れると解消することを確認しています（[SideStore #1616](https://github.com/SideStore/SideStore/issues/1616)）。
- LiveContainer で使う場合は、SOLBE の個別設定で「Fix File Picker」をオンにしてください。使えるメモリ上限は SOLBE 側ではなく LiveContainer 本体の署名で決まります。

## ビルド

Mac、Xcode 27 以上（iOS 27 SDK）、Metal Toolchain、Python 3.10 以上、iOS 26 以上の iPhone が必要です。Swift パッケージとフィルム用テーブルはリポジトリに入っているため、ビルド時に Python 版のフィルムエンジンやモデルを取得する必要はありません。

- アプリの入口は `ios/SOLBEApp/SOLBEApp.swift` です。
- `ios/Packages/SpektrafilmCore` はフィルム現像を行う spektrafilm の Swift 移植版です。
- `OpticalBokehKit` はレンズのボケを描画します。
- `depth_generator/optical_sim` にはレンズデータと変換スクリプトがあります。

1. リポジトリのルートで、Metal Toolchain が未導入なら `xcodebuild -downloadComponent MetalToolchain` を実行します。
2. 実機で動かす場合は `ios/Scripts/generate_xcodeproj.py` の `PRODUCT_BUNDLE_IDENTIFIER` を自分の値に変え、`python3 ios/Scripts/generate_xcodeproj.py` を実行して `ios/SOLBE.xcodeproj` を開きます。
3. SOLBE ターゲットの Signing & Capabilities で自分の開発チームを選び、Increased Memory Limit が有効なプロファイルで署名して実機実行します。
4. arm64 の Release 用 IPA を作るときは `bash ios/Scripts/build_ipa.sh` を実行します。プロジェクトを再生成し、`ios/build` の前回の出力を上書きして仮署名の `ios/build/SOLBE.ipa` を作ります。インストール時は自分の証明書とプロファイルで署名し直してください。

リリースの IPA はタグから [リリース用ワークフロー](.github/workflows/release.yml) で自動ビルド・添付しています。

## 課題

- ボケの精度は Depth Pro 2 の精度に左右される。多眼入力や LiDAR の使用は検討の価値あり。
- 深度推定では輪郭の中間深度を前景と背景に分けきれず、元の輪郭が残ることがある。NN モデルでの分離を試作したが不採用。
- 元レンズのボケ（PSF）を測り、目標レンズのボケに変える残差カーネルを解く方式を試作したが現状不採用。入力レンズのボケの形が残る。
- スペクトルは RGB からの推定で、鮮やかな色ほど誤差が出やすい。センサー値からフィルム各層の感光量を直接求める方式を試作中（未完成）。
- DIR カプラーの強さは推定値。ネガ全銘柄に同じ値を使っている。

## ライセンス

SOLBE は [Andrea Volpato 作の spektrafilm](https://github.com/andreavolpato/spektrafilm) を基にした非公式の [GPLv3](LICENSE) アプリです。フィルム・印画紙プロファイルと派生 LUT は [CC BY-SA 4.0](SPEKTRAFILM_LICENSE.txt) です。詳細は[変更点](CHANGELOG.txt)と[データの出典・謝辞](THIRD_PARTY_NOTICES.md)を見てください。記載の商標は各権利者に帰属し、SOLBE は各社と無関係です。

[LaMa](https://github.com/advimman/lama) と [john-rocky（Daisuke Majima）による Core ML 版](https://huggingface.co/mlboydaisuke/LaMa-CoreML) は [Apache 2.0](APACHE-2.0.txt) です。SOLBE では 63 テンソルを FP32 のまま残して FP16 化し、コンパイル後に Apple Archive にしています（[取得元 ZIP とハッシュ](THIRD_PARTY_NOTICES.md#lama)）。
