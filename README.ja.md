<img src="icon.png" width="128" alt="SOLBE のアイコン">

# SOLBE

[English](README.md)

Simulated Optics, Lens Bokeh & Emulsion

スマートフォンの写真に大口径レンズのボケを乗せ、フィルムで撮って印画紙に焼いた色と粒を計算する iOS アプリです。

フィルム処理は [spektrafilm](https://github.com/andreavolpato/spektrafilm) の Swift / Metal 移植をベースに、粒状とスキャナーを作り替えています。フィルム処理だけなら IPA 単体で動きます。ボケ機能には追加のファイルが 4 つ必要です。

## 追加ファイル

写真を 1 枚開いてレンズ画面の「ファイル」から取り込みます。

- `lenspacks_hc3.aar`（Releases）: Hasselblad HC 50 II・80・150 のレンズデータ
- `lama_w1.aar`（Releases）: 背景補完用 LaMa モデル
- `depthpro2-s_w1.aar`（非配布・非商用の研究目的限定）: プレビュー用 Depth Pro 2 S
- `depthpro2-h_t2_w8.aar`（非配布・非商用の研究目的限定）: 書き出し用 Depth Pro 2 H+

Depth Pro 2 の作成手順（Colab のみ、Mac 不要）は [ARCHIVES.ja.md](ARCHIVES.ja.md)、設計データからの追加レンズ作成は [ARCHIVES.ja.md の「自作レンズ」](ARCHIVES.ja.md#自作レンズ)にまとめています。

## 入力

[Adobe Project Indigo](https://research.adobe.com/articles/indigo/indigo.html) の DNG が一番向いています。

- マルチフレーム合成かつ、デモザイク前の Bayer RAW のまま保存される
- 暗めに撮った複数枚を重ねるので、シングル DNG より白飛びしにくい。入力が白飛びしていると、ネガのハイライトは再現しにくい

ProRAW や通常の DNG、HEIC、JPEG、PNG、TIFF も開けます。

## 処理

### 現像

RAW は `CIRAWFilter` でリニア RGB に現像します。粒に干渉しないよう、シャープ処理は切っています。

### ボケ

フィルム感光前のリニア光で計算するため、ボケの上にも粒が乗ります。Depth Pro 2 の深度マップと合焦位置・F 値から画素ごとの錯乱円（CoC）を求め、特許設計を 7 波長・8 像高で光線追跡した PSF を使います。

1. 深度マップを写真の輪郭に合わせて CoC を算出し、入力レンズ由来のボケを半径の 2 乗の差で差し引きます。
2. 前景に隠れた背景を、混色した輪郭外側の帯を除いて LaMa で補完します。
3. 輪郭の画素で混ざった前景と背景の色を分離します。
4. CoC ごとの層に分けて PSF の形に光を広げ、ピント面より奥では玉ボケを描き直します。
5. 背景は奥から手前、前景は手前から奥へ合成し、最後に前景を重ねます。
6. 周辺減光、ガラスの色、内面反射によるベーリンググレアを加えます。

### フィルム

1. Hanatos 2025、Arctic 2026 (beta)、または Mallett 2019 で RGB をスペクトルに近似し、各層の分光感度を掛けて感光量にします。
2. 乳剤内の光散乱と、ベース面反射の多段ハレーションを加えます。
3. 特性曲線で色素濃度に変換し、DIR カプラーによる層内・層間・周囲への現像抑制を計算します。
4. 色素の雲を配置して画素ごとに積分し、データシートの粒状度に合わせて粒を作ります。プレビューはガウス近似です。

### プリントとスキャン

プリントでは、オレンジベース込みのネガに引き伸ばし機の光を通し、印画紙の分光感度と特性曲線でもう一度感光・現像を計算します。

直接スキャンでは、スキャナーごとの分光特性でフィルムを読み取ります。ネガは銘柄・機種・色ごとのガンマで反転して灰の色ずれを抑え、SP-3000 と HS-1800 のカラーネガには線形と対数の 2 段色変換を掛けてラボスキャンに寄せます。リバーサルは機種別の固定色補正で透過光を目視に近づけます。

## インストール

iOS 26 以上の iPhone が必要です。ボケ機能は GPU に Neural Accelerator があり、メモリ 12 GB 以上の機種（iPhone 17 Pro、iPhone Air など）向けです。

[Releases](https://github.com/shibten/SOLBE/releases) から IPA と配布アーカイブを取得し、[AltStore](https://altstore.io/)、[SideStore](https://sidestore.io/)、[iloader](https://iloader.app/) などで自分の Apple ID（無料可）で署名してサイドロードします。

- SideStore 0.7.0 と無料 Apple ID では Increased Memory Limit が外れてメモリ上限が約 3.3 GB になり、書き出し中に落ちることがあります。iloader で入れ直すか（[SideStore #1616](https://github.com/SideStore/SideStore/issues/1616)）、書き出し画面の「メモリ保護（解像度上限）」をオンにしてください。
- LiveContainer では SOLBE の個別設定で「Fix File Picker」をオンにします。メモリ上限は LiveContainer 本体の署名で決まります。

## ビルド

Mac、Xcode 27 以上（iOS 27 SDK）、Metal Toolchain、Python 3.10 以上が必要です。

1. Metal Toolchain が未導入なら `xcodebuild -downloadComponent MetalToolchain` を実行します。
2. `ios/Scripts/generate_xcodeproj.py` の `PRODUCT_BUNDLE_IDENTIFIER` を変更し、`python3 ios/Scripts/generate_xcodeproj.py` で `ios/SOLBE.xcodeproj` を生成します。
3. Xcode の Signing & Capabilities で開発チームを選び、Increased Memory Limit が有効なプロファイルで実機実行します。
4. arm64 Release の仮署名 IPA は `bash ios/Scripts/build_ipa.sh` で `ios/build/SOLBE.ipa` に出力できます。

リリース IPA はタグから [リリース用ワークフロー](.github/workflows/release.yml) で自動ビルドしています。

## 課題

- ボケの精度は Depth Pro 2 の精度に左右される。多眼入力や LiDAR の使用は検討の価値あり。
- 深度推定では輪郭の中間深度を前景と背景に分けきれず、元の輪郭が残ることがある。NN モデルでの分離を試作したが不採用。
- 元レンズのボケ（PSF）を測り、目標レンズのボケに変える残差カーネルを解く方式を試作したが現状不採用。入力レンズのボケの形が残る。
- スペクトルは RGB からの推定で、鮮やかな色ほど誤差が出やすい。センサー値からフィルム各層の感光量を直接求める方式を試作中（未完成）。
- DIR カプラーの強さは推定値。ネガ全銘柄に同じ値を使っている。

## ライセンス

SOLBE は [Andrea Volpato 作の spektrafilm](https://github.com/andreavolpato/spektrafilm) を基にした非公式の [GPLv3](LICENSE) アプリです。フィルム・印画紙プロファイルと派生 LUT は [CC BY-SA 4.0](SPEKTRAFILM_LICENSE.txt) です。詳細は[変更点](CHANGELOG.txt)と[データの出典・謝辞](THIRD_PARTY_NOTICES.md)を見てください。記載の商標は各権利者に帰属し、SOLBE は各社と無関係です。

[LaMa](https://github.com/advimman/lama) と [john-rocky（Daisuke Majima）による Core ML 版](https://huggingface.co/mlboydaisuke/LaMa-CoreML) は [Apache 2.0](APACHE-2.0.txt) です。SOLBE では FP16 化・コンパイルした Apple Archive として配布しています（[取得元 ZIP とハッシュ](THIRD_PARTY_NOTICES.md#lama)）。
