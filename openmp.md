# OpenMP（target指示文）実装の概要

OpenMP（target指示文）を用いた$N$体計算コード（直接法）の実装概要の紹介

## 実装方法

* GPU上で計算させたいfor文に指示文を追加

   ```c++
   #pragma omp target teams distribute parallel for simd
   for(int32_t ii = 0; ii < num; ii++){
     ...
   }
   ```

  * simd 指示節の指定はなくても良い
  * オプション：スレッドブロックあたりのスレッド数を示唆

     ```c++
     #pragma omp target teams distribute parallel for simd thread_limit(256)
     for(int32_t ii = 0; ii < num; ii++){
       ...
     }
     ```

  * loop 指示節を使用する場合の実装

     ```c++
     #pragma omp target teams loop
     for(int32_t ii = 0; ii < num; ii++){
       ...
     }
     ```

    * オプション：スレッドブロックあたりのスレッド数を示唆

       ```c++
       #pragma omp target teams loop thread_limit(256)
       for(int32_t ii = 0; ii < num; ii++){
         ...
       }
       ```

* （Unified Memoryを使わない場合）データ指示文を追加
  1. GPU上のメモリ確保

     ```c++
     #pragma omp target enter data map(alloc: ptr[0:num])
     ```

  2. CPUからGPUへのデータ転送

     ```c++
     #pragma omp target update to(ptr[0:num])
     ```

  3. GPUからCPUへのデータ転送

     ```c++
     #pragma omp target update from(ptr[0:num])
     ```

  4. GPU上のメモリ解放

     ```c++
     #pragma omp target exit data map(delete: ptr[0:num])
     ```

## 実装例

| ソースコード | 実装概要 | 備考 |
| ---- | ---- | ---- |
| [cpp/openmp/0_dist/nbody_leapfrog2.cpp](/cpp/openmp/0_dist/nbody_leapfrog2.cpp) | distribute指示節を用いた実装，Unified Memoryを用いた実装，Leapfrog法 | |
| [cpp/openmp/1_dist_data/nbody_leapfrog2.cpp](/cpp/openmp/1_dist_data/nbody_leapfrog2.cpp) | distribute指示節を用いた実装，データ指示文を用いた実装，Leapfrog法 | |
| [cpp/openmp/a_loop/nbody_leapfrog2.cpp](/cpp/openmp/a_loop/nbody_leapfrog2.cpp) | loop指示節を用いた実装，Unified Memoryを用いた実装，Leapfrog法 | |
| [cpp/openmp/b_loop_data/nbody_leapfrog2.cpp](/cpp/openmp/b_loop_data/nbody_leapfrog2.cpp) | loop指示節を用いた実装，データ指示文を用いた実装，Leapfrog法 | |
| [cpp/openmp/0_dist/nbody_hermite4.cpp](/cpp/openmp/0_dist/nbody_hermite4.cpp) | distribute指示節を用いた実装，Unified Memoryを用いた実装，Hermite法 | |
| [cpp/openmp/1_dist_data/nbody_hermite4.cpp](/cpp/openmp/1_dist_data/nbody_hermite4.cpp) | distribute指示節を用いた実装，データ指示文を用いた実装，Hermite法 | |
| [cpp/openmp/a_loop/nbody_hermite4.cpp](/cpp/openmp/a_loop/nbody_hermite4.cpp) | loop指示節を用いた実装，Unified Memoryを用いた実装，Hermite法 | |
| [cpp/openmp/b_loop_data/nbody_hermite4.cpp](/cpp/openmp/b_loop_data/nbody_hermite4.cpp) | loop指示節を用いた実装，データ指示文を用いた実装，Hermite法 | |

* Hermite法の全関数のGPU化について（2026年12月に更新）
  * 以前は，GPU上で動作させると正常に動作しなくなる関数（`sort_particles`，`set_time_step`，`reset_particle_time`）があったため，マクロ `EXEC_SMALL_FUNC_ON_HOST` を用いてCPU上で動作させていた
  * 原因は，これらの関数が構造体（`type::nbody`）を経由してポインタを使っていたことであった（コンパイラのバグではなかった）
    * データ指示文を用いた実装では，構造体のメンバーであるポインタはGPU上のアドレスに変換されないため，GPU上のコピーではなくCPU上の配列を参照してしまう（修正前のコードで `EXEC_SMALL_FUNC_ON_HOST` を無効にすると，計算結果が NaN になることを確認した）
    * Unified Memoryを用いた実装では，構造体そのものがスタック上にあり，`-gpu=mem:managed` でGPUからアクセスできるようになるのはヒープ上に確保したメモリだけなので，HMM（Heterogeneous Memory Management）が使えない環境ではGPUからアクセスできないと考えられる（HMMが使える環境では修正前のコードでも動作することを確認した）
  * ポインタをローカル変数に取り出してから使うように修正し，`EXEC_SMALL_FUNC_ON_HOST` を削除した（全ての関数をGPU上で実行する）

* NVIDIA HPC SDKの不具合への対処（2026年12月時点）
  * GPU上で，16バイト境界に揃えた `float` の4要素の構造体（`util::type::vec4<float>`，`util::type::vec3<float>`）を丸ごと代入すると，先頭の要素しか書き込まれない
    * OpenACC: nvc++ 26.5，26.9，26.11 で発生
    * OpenMP target: nvc++ 26.5 で発生，26.9 以降では発生しない
    * nvc++ 25.9（Miyabi-G）では，OpenACC・OpenMP target とも発生しない
  * NVIDIA HPC SDKでOpenACCを使う場合と，26.9より前の版でOpenMPを使う場合に限り，これらの型を8バイト境界に揃えるようにしている（[cpp/util/type.hpp](/cpp/util/type.hpp) のマクロ `UTIL_TYPE_VEC_ALIGN_FACTOR`）

## NVIDIA HPC SDKに関する情報

### コンパイル・リンク

* 標準的な引数（コンパイル時）

  ```sh
  -mp=gpu -gpu=cc90 -Minfo=accel,opt,mp # OpenMPを使用してGPU化，cc90（NVIDIA H100）向けに最適化，GPUオフローディングや性能最適化に関するコンパイラメッセージを出力
  -mp=gpu -gpu=cc90,mem:unified -Minfo=accel,opt,mp # NVIDIA GH200上でUnified Memoryを使用する際のお勧め設定
  -mp=gpu -gpu=cc90,mem:managed -Minfo=accel,opt,mp # NVIDIA GH200以外の環境（x86 CPUとNVIDIA GPUの組み合わせ）でUnified Memoryを使用する際の設定
  ```

* 標準的な引数（リンク時）

  ```sh
  -mp=gpu      # 指定し忘れると，GPU上では動作しない
  -gpu=mem:unified # Unified Memory 使用時にはこれもつける（NVIDIA GH200）
  -gpu=mem:managed # Unified Memory 使用時にはこれもつける（NVIDIA GH200以外の環境：x86 CPUとNVIDIA GPUの組み合わせ）
  ```

### 実行時

* デバッグ時に便利な環境変数

  ```sh
  NVCOMPILER_ACC_NOTIFY=1 ./a.out # GPU 上でカーネルが実行される度に情報を出力する
  NVCOMPILER_ACC_NOTIFY=3 ./a.out # CPU-GPU 間のデータ転送に関する情報も出力する
  NVCOMPILER_ACC_TIME=1 ./a.out   # CPU-GPU 間のデータ転送および GPU 上での実行時間を出力する
  ```
