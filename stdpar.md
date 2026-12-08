# C++17の標準言語規格を用いた実装の概要

C++17の標準言語規格を用いた$N$体計算コード（直接法）の実装概要の紹介

## 実装方法

* algorithm, execution を include

   ```c++
   #include <algorithm>
   #include <execution>
   ```

* GPU上で計算させたいfor文を`std::for_each_n`に置換

   ```c++
   std::for_each_n(std::execution::par, boost::iterators::counting_iterator<int32_t>(0), num, [=](const int32_t ii){
     ...
   });
   ```

  * 実装方法は他にもあるが，ある程度長いfor文については上記の方法が最短コース
    * 並列版アルゴリズムが提供されている関数については，`std::execution::par`を追加するだけで良い

       ```c++
       std::sort(std::execution::par, begin(), end());
       ```

  * counting_iterator の実装
    * 取り得る実装方針
      * 別途自分で実装する
      * thrustなどのライブラリから呼ぶ
    * ここではBoost C++から呼ぶこととした
      * 作業量をなるべく減らすため，ライブラリ使用を選択
      * 可搬性（NVIDIA HPC SDK以外のコンパイラでもコンパイルできるようにしておく）ためにthrustは対象外とした

## 実装例

| ソースコード | 実装概要 | 備考 |
| ---- | ---- | ---- |
| [cpp/stdpar/nbody_leapfrog2.cpp](/cpp/stdpar/nbody_leapfrog2.cpp) | Leapfrog法 | |
| [cpp/stdpar/nbody_hermite4.cpp](/cpp/stdpar/nbody_hermite4.cpp) | Hermite法 | |

* Hermite法の全関数のGPU化について（2026年12月に更新）
  * 以前は，GPU上で動作させると正常に動作しなくなる関数（`sort_particles`，`set_time_step`，`reset_particle_time`）があったため，マクロ `EXEC_SMALL_FUNC_ON_HOST` を用いてCPU上で動作させていた
  * 原因は，これらの関数がスタック上の構造体（`type::nbody`）をラムダ式の中から参照していたことと考えられる（コンパイラのバグではなかった）
    * `-gpu=mem:managed` でGPUからアクセスできるようになるのはヒープ上に確保したメモリであり，HMM（Heterogeneous Memory Management）が使えない環境ではスタック上の変数にはアクセスできない
    * HMMが使える環境（NVIDIA GH200，HMMに対応したドライバのx86 CPU + NVIDIA GPU）では，修正前のコードでも動作することを確認した
  * ポインタをローカル変数に取り出してから使うように修正し，`EXEC_SMALL_FUNC_ON_HOST` を削除した（全ての関数をGPU上で実行する）

## NVIDIA HPC SDKに関する情報

### コンパイル・リンク

* 標準的な引数（コンパイル時）

  ```sh
  -stdpar=gpu -gpu=cc90 -Minfo=accel,opt,stdpar # 標準言語規格を使用してGPU化，cc90（NVIDIA H100）向けに最適化，GPUオフローディングや性能最適化に関するコンパイラメッセージを出力
  -stdpar=multicore -Minfo=opt,stdpar # 標準言語規格を使用してマルチコアCPU向けに並列化，性能最適化に関するコンパイラメッセージを出力
  ```

* 標準的な引数（リンク時）

  ```sh
  -stdpar=gpu # GPU化した場合
  ```
