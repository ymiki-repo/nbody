# Solomon 実装の概要

[Solomon](https://github.com/ymiki-repo/solomon) を用いた$N$体計算コード（直接法）の実装概要の紹介

## Solomon の概要

* Solomon (Simple Off-LOading Macros Orchestrating multiple Notations) は，GPU 向けの指示文である OpenACC や OpenMP target のインタフェースを統合したマクロライブラリです
  * [OpenACC](openacc.md) と [OpenMP target](openmp.md) の両方に対応したコードを簡易に実装できるようになります
  * 実装の概要は [Solomonのリポジトリ](https://github.com/ymiki-repo/solomon) 中の [日本語版README](https://github.com/ymiki-repo/solomon/blob/main/README_jp.md) を参照してください
  * 実装の詳細は [Miki & Hanawa (2024, IEEE Access, vol. 12, pp. 181644-181665)](https://doi.org/10.1109/ACCESS.2024.3509380) を参照してください
    * Solomon を利用した論文においては，[Miki & Hanawa (2024, IEEE Access, vol. 12, pp. 181644-181665)](https://doi.org/10.1109/ACCESS.2024.3509380) を引用してください

## Solomon v2 での記法の変更（2026年12月に v2.0.1 へ更新）

* Solomon v2.0.0 以降では，マクロ名に `SOLOMON_`（指示文）または `SOLOMON_CLAUSE_`（指示節）の接頭辞が付きました
  * 例： `OFFLOAD(AS_INDEPENDENT)` は `SOLOMON_OFFLOAD(SOLOMON_CLAUSE_INDEPENDENT)` になりました
  * 動作モードを指定するコンパイルフラグも `-DSOLOMON_OFFLOAD_BY_*` になりました（従来の `-DOFFLOAD_BY_*` も使えます）
  * v1.x の記法のコードは，`-DSOLOMON_WITH_SHORT_NAMES` を付けてコンパイルすればそのまま使えます
  * 新旧の対応表と移行スクリプトは Solomon の [misc/migrate/](https://github.com/ymiki-repo/solomon/tree/main/misc/migrate) にあります
* 既に clone 済みのリポジトリでは，`git pull` の後に `git submodule update --init` で Solomon を更新してください

## 実装方法

* Solomon のヘッダファイルをインクルード

   ```c++
   #include <solomon.hpp>
   ```

* GPU上で計算させたいfor文に指示文を追加

   ```c++
   SOLOMON_OFFLOAD(SOLOMON_CLAUSE_INDEPENDENT)
   for(int32_t ii = 0; ii < num; ii++){
     ...
   }
   ```

  * オプション：スレッドブロックあたりのスレッド数を示唆

     ```c++
     SOLOMON_OFFLOAD(SOLOMON_CLAUSE_INDEPENDENT, SOLOMON_CLAUSE_NUM_THREADS(256))
     for(int32_t ii = 0; ii < num; ii++){
       ...
     }
     ```

* （Unified Memoryを使わない場合）データ指示文を追加
  1. GPU上のメモリ確保

     ```c++
     SOLOMON_MALLOC_ON_DEVICE(ptr[0:num])
     ```

  2. CPUからGPUへのデータ転送

     ```c++
     SOLOMON_MEMCPY_H2D(ptr[0:num])
     ```

  3. GPUからCPUへのデータ転送

     ```c++
     SOLOMON_MEMCPY_D2H(ptr[0:num])
     ```

  4. GPU上のメモリ解放

     ```c++
     SOLOMON_FREE_FROM_DEVICE(ptr[0:num])
     ```

## 実装例

| ソースコード | 実装概要 | 備考 |
| ---- | ---- | ---- |
| [cpp/solomon/sample/nbody_leapfrog2.cpp](/cpp/solomon/sample/nbody_leapfrog2.cpp) | データ指示文を用いた実装，Leapfrog法 | |
| [cpp/solomon/sample/nbody_hermite4.cpp](/cpp/solomon/sample/nbody_hermite4.cpp) | データ指示文を用いた実装，Hermite法 | |

* Hermite法の全関数のGPU化について（2026年12月に更新）
  * 以前は，GPU上で動作させると正常に動作しなくなる関数（`sort_particles`，`set_time_step`，`reset_particle_time`）があったため，マクロ `EXEC_SMALL_FUNC_ON_HOST` を用いてCPU上で動作させていた
  * 原因は，これらの関数が構造体（`type::nbody`）を経由してポインタを使っていたことであった（コンパイラのバグではなかった）
    * データ指示文を用いた実装では，構造体のメンバーであるポインタはGPU上のアドレスに変換されないため，GPU上のコピーではなくCPU上の配列を参照してしまう（修正前のコードで `EXEC_SMALL_FUNC_ON_HOST` を無効にすると，計算結果が NaN になることを確認した）
    * Unified Memoryを用いた実装では，構造体そのものがスタック上にあり，`-gpu=mem:managed` でGPUからアクセスできるようになるのはヒープ上に確保したメモリだけなので，HMM（Heterogeneous Memory Management）が使えない環境ではGPUからアクセスできないと考えられる（HMMが使える環境では修正前のコードでも動作することを確認した）
  * ポインタをローカル変数に取り出してから使うように修正し，`EXEC_SMALL_FUNC_ON_HOST` を削除した（全ての関数をGPU上で実行する）

* NVIDIA HPC SDKの不具合への対処（2026年12月時点）
  * GPU上で，16バイト境界に揃えた `float` の4要素の構造体（`util::type::vec4<float>`，`util::type::vec3<float>`）を丸ごと代入すると，先頭の要素しか書き込まれない
    * OpenACC（Solomonのバックエンドとして使う場合も含む）: nvc++ 26.5，26.9，26.11 で発生
    * OpenMP target: nvc++ 26.5 で発生，26.9 以降では発生しない
    * nvc++ 25.9（Miyabi-G）では，OpenACC・OpenMP target とも発生しない
  * NVIDIA HPC SDKでOpenACCを使う場合と，26.9より前の版でOpenMPを使う場合に限り，これらの型を8バイト境界に揃えるようにしている（[cpp/util/type.hpp](/cpp/util/type.hpp) のマクロ `UTIL_TYPE_VEC_ALIGN_FACTOR`）

## コンパイル方法

* コンパイラオプションを用いて，[OpenACC](openacc.md) または [OpenMP target](openmp.md) を有効化してください
* Solomon のパス（`solomon.hpp` があるディレクトリ）を `-I/path/to/solomon` などとして指示してください
* 下記のコンパイルフラグを用いて，Solomon の動作モードを指定してください

  | コンパイルフラグ | 使用されるバックエンド | 備考 |
  | ---- | ---- | ---- |
  | `-DSOLOMON_OFFLOAD_BY_OPENACC` | OpenACC | デフォルトでは `kernels` 構文を使用 |
  | `-DSOLOMON_OFFLOAD_BY_OPENACC -DSOLOMON_OFFLOAD_BY_OPENACC_PARALLEL` | OpenACC | デフォルトでは `parallel` 構文を使用 |
  | `-DSOLOMON_OFFLOAD_BY_OPENMP_TARGET` | OpenMP target | デフォルトでは `loop` 指示文を使用 |
  | `-DSOLOMON_OFFLOAD_BY_OPENMP_TARGET -DSOLOMON_OFFLOAD_BY_OPENMP_TARGET_DISTRIBUTE` | OpenMP target | デフォルトでは `distribute` 指示文を使用 |
  | | 縮退モード | OpenMP を用いたマルチコアCPU向けのスレッド並列 |

  * 注意： コンパイルフラグとして `-DSOLOMON_OFFLOAD_BY_OPENACC` を渡しても，使用するコンパイラに対して OpenACC を有効にするフラグ（例： NVIDIA HPC SDKにおいては`-acc`）を渡していない場合には，`-DSOLOMON_OFFLOAD_BY_OPENACC` については自動的に無効化されます
  * v1.x の `-DOFFLOAD_BY_*` も引き続き使えます
