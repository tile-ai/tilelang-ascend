# 算子测试提交指南

本文档介绍如何为 `examples/`以及`examples_experiment/` 下的算子编写 Pytest 测试并提交,用于把算子从 `bench_test.sh` 的脚本执行方式迁移到 Pytest。

老流程判断算子对不对,是去 stdout 里 grep `Kernel Output Match!` 这句话 —— 算子把这句话打出来就算过,哪怕结果是错的。新流程用真的数值断言。

相关文档:

- [`pytest_marker_guide.md`](pytest_marker_guide.md) —— `low_priority` / `ci_skip` 标签怎么用
- [`coverage_guide.md`](coverage_guide.md) —— 覆盖率怎么统计、报告在哪

---

## 大致流程

```
① 从 ascendc_pto 中fork当前仓库
② 查登记表，拿到你的测试该叫什么名字
③ 照样板写测试
④ 本地跑通 + 格式检查
⑤ 提 PR，base 选 ascendc_pto
⑥ 等 CI（约 11 分钟）
```

**你只需要交一个文件:你写的那个测试。**登记表已经为大部分算子预留好了测试文件名,**不用改它**，如果有新增算子需要修改，但是修改该文件会触发全量测试需要注意。

---

## 一、你可以提交什么

打开 `ci/operator_test_manifest.yaml`,里面按目录分组列出了算子和对应的测试文件:

```yaml
  examples/xattention/expert_v1/kernel.py: examples/xattention/test_xattention.py
```

- **冒号左边**:算子文件
- **冒号右边**:你要新建的测试文件,完整路径,照抄,一个字都别改
- 如果有新增算子需要参照该文件进行修改，同时注意不要有重名的test文件

一条登记只有在测试文件真实存在时才生效。文件没建之前,那个算子照常由 `bench_test.sh` 跑,不受影响。

算子文件和测试文件不一定在同一个目录,比如上面这条,测试里要按冒号左边的路径加载算子。算子文件被移动或删除后,对应登记会失效,`python scripts/ci/resolve_operator_tests.py validate` 会列出这类条目,这时要把冒号左边改成算子的新路径。

---

## 二、照样板写

样板:**`examples/batch_gemm/test_batch_gemm.py`**

打开它照着写。**算子原文件一个字都别改。**

样板里那 20 行同时示范了三件事,下面逐条说。

### 红线:加载算子的那句,必须写在测试函数里面

```python
# ✗ 写在模块顶层 —— pytest 收集阶段就会执行算子
EXAMPLE = _load_example()

def test_xxx():
    ...
```

```python
# ✓ 写在测试函数里 —— 真正跑这个测试时才执行
def test_xxx():
    example = _load_example()
```

pytest 分两步:先「收集」(把每个 `test_*.py` import 一遍,看看里面有哪些测试),再「运行」。

写模块顶层的话,算子在**收集阶段**就跑了。这时候它一旦失败,pytest 认为是「这个文件读不进来」,后果比测试失败严重得多:

```
顶层加载：  Interrupted: 1 error during collection   → 同一批里其它文件一个都没跑
函数内加载：1 failed, 3 passed                        → 只死自己那一个
```

写在函数里,收集阶段只读测试文件本身那几行 import,完全不碰 NPU。

**这一条比下面所有内容都重要。**

### 算子顶层有 `parse_args()` 的,要把 `sys.argv` 换掉

不少算子在顶层就解析命令行:

```python
args = parser.parse_args()      # 它去读 sys.argv
```

而 CI 跑的是 `pytest --forked -n 4 -m "..."` 这样的命令(只提交已登记的测试文件时为 `-n 4`,改动算子目录或触发全量时为 `-n 8`),`sys.argv` 里全是 pytest 的参数。算子的 parser 不认识 `--forked`,直接 `SystemExit`。

所以加载前把 `sys.argv` 临时换成算子自己的样子,加载完换回来 —— 样板里就是这么写的:

```python
original_argv = sys.argv
try:
    # batch_gemm.py parses arguments at import time. Hide Pytest arguments
    # while loading it without changing the original Example.
    sys.argv = [str(source)]
    spec.loader.exec_module(module)
finally:
    sys.argv = original_argv
```

`finally` 里那句一定要有:算子中途抛异常时也得把 `sys.argv` 还回去,否则后面的测试全遭殃。

要指定 shape 就把参数拼进去:

```python
sys.argv = [str(source), "--m", str(m), "--n", str(n), "--k", str(k)]
```

### 三种写法,按你的算子是什么结构挑一种

**A. 算子有现成函数可以调**(`main()` / `check_case()` / `batch_matmul()` 之类)

加载完直接调它,最省事,样板就是这一种:

```python
def test_batch_gemm_accuracy() -> None:
    example = _load_example()
    kernel = example.batch_matmul(batch, m, n, k, block_M=128, block_N=256, K_L1=64)
    ...
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
```

**B. 算子没有 `if __name__ == "__main__"`,顶层直接跑完并断言**

`exec_module` 执行完就等于算子跑完、精度也比完了,异常自然抛给 pytest。测试体就一行:

```python
def test_silu_run() -> None:
    _load_example()
```

**C. 算子的活儿写在 `if __name__ == "__main__":` 里**

这种文件被 import 时那段**根本不执行**(因为 `__name__` 不是 `__main__`),要用 `runpy` 指定名字来跑:

```python
import runpy
import sys
from pathlib import Path


def _run_example(*argv) -> None:
    source = Path(__file__).parent / "expert_v1" / "kernel.py"
    original_argv = sys.argv
    try:
        sys.argv = [str(source), *argv]
        runpy.run_path(str(source), run_name="__main__")
    finally:
        sys.argv = original_argv
```

### 确认测试真的跑了算子,失败会抛出来

下面两种写法 pytest 都会显示 `passed`,但算子根本没被检查:

- **只找到了文件,没有执行。**`spec_from_file_location` 只是定位文件,后面必须有 `module_from_spec` + `exec_module`(写法 A、B)或 `runpy.run_path`(写法 C),算子才会运行。
- **失败没有抛出来。**测试函数返回 `False` 或 `(False, ...)`,pytest 照样记 `passed`,只给一条 warning。有的算子比对不通过时只 `print`、不报错(例如 `if torch.allclose(...): print(...) else: print(...)`),这种要在测试里自己断言,比如调用它的比对函数拿到结果再 `assert`。

写完把算子的金标临时改坏跑一次,测试应该 `failed`;仍然 `passed` 就说明属于上面两种情况。

### 算子会清编译缓存的,要隔离缓存目录

有的算子在顶层或被测试调用的函数里执行 `tilelang.cache.clear_cache()`。CI 是多进程并行(`-n 4` 或 `-n 8`),清的是共享的缓存目录,会把同一批其它测试正在编译的 kernel 删掉。这种测试加一个 fixture,把缓存目录临时指到用例自己的临时目录:

```python
@pytest.fixture
def isolated_kernel_cache(tmp_path):
    import tilelang.cache

    previous = tilelang.cache.get_cache_dir()
    tilelang.cache.set_cache_dir(str(tmp_path))
    try:
        yield
    finally:
        tilelang.cache.set_cache_dir(str(previous))


def test_xxx(isolated_kernel_cache) -> None:
    _load_example()
```

`clear_cache()` 只删当前设置的目录,这样删掉的只是这个用例自己的缓存。只写在 `if __name__ == "__main__":` 里、测试又没有用写法 C 执行它的,不受影响。

---

## 三、提交前检查

### 1. 本地跑通

运行前请参考仓库的doc文件自行完成基本环境配置；

完成环境配置后

```bash
python3 -m pytest examples/<目录>/test_<算子>.py -v
```

**看到 `passed` 才算过:**

```
============================= test session starts ==============================
collected 1 item

examples/batch_gemm/test_batch_gemm.py::test_batch_gemm_accuracy PASSED  [100%]

============================== 1 passed in 12.36s ==============================
```

写了几个 case 就是 `N passed`,数字对上你写的个数。


### 2. 确认文件名和登记表一致

再核对一遍路径和文件名,和登记表冒号右边**完全一样**。

名字对不上不会当场报错,但那个测试**不会被 Pytest 接管** —— 它会被当成普通脚本由 `bench_test.sh` 收走执行,而 pytest 风格的文件直接 `python` 跑是不干活的,CI 那一格就会红。日志里会有一句 `operator test(s) matching no manifest entry`,把没认领的文件名列出来,照着改就行。

改完再跑一遍上面的「查」确认全绿,然后**把 ruff 改过的版本提交上去**。

### 3. 只提交 test 文件

**只允许新增 `test_*.py`,不允许修改仓库里的任何其他文件。**

```
你的算子文件本身                     ← 一个字都别改
ci/operator_test_manifest.yaml       ← 名字已经预留好了，不用改，如果有新增算子需要修改，但是修改该文件会触发全量测试需要注意
```

提之前 `git status` 看一眼,或者在 PR 的 **Files changed** 页面确认:**列表里应该只有你新建的 test 文件。**

**一次可以提交多个测试。**几个算子写完放一个 PR 里没问题,CI 按改动文件所在的一级目录增量执行,只跑这些目录下的测试和脚本,不会跑全量。

如果同一个 PR 还修改了 `testing/python/` 下的测试，CI 会保留已选中的示例目录，并运行框架测试。只修改 `testing/python/` 下的 `.py` 文件时，若文件都在同一个一级子目录，Pytest 运行该目录。跨多个一级子目录时，最多 3 个文件按文件运行，超过 3 个文件则运行全量框架测试。

算子测试清单解析失败会使 CI 失败。若算子 Pytest 与传统脚本分开执行，汇总会标明执行范围和命令退出状态，算子文件数不代表通过的用例数。可在仓库根目录用 Bash 4 或更高版本运行 `bash scripts/ci/test_detect_changes.sh` 检查分流逻辑，无需 NPU。

---

## 总结

```
从 ascendc_pto 切分支 → 查登记表拿文件名 → 照 test_batch_gemm.py 写
→ 本地跑通 + ruff 检查 → PR 提到 ascendc_pto
```

写测试时守住这六条:

1. **加载算子那句写在测试函数里**,不写模块顶层 —— 写顶层的话一个算子失败会让整批测试 `Interrupted`
2. 算子顶层有 `parse_args()` 的,**加载前后换掉 `sys.argv`**
3. **别用 `subprocess` 包装原脚本** —— 覆盖率会记成 0
4. **shape 挑小的** —— CI 是多进程并行(`-n 4` 或 `-n 8`),照抄原文件的大 shape 容易 OOM
5. **确认真的执行了算子、失败会抛出来** —— 把金标改坏跑一次,应该 `failed`
6. 算子会 `clear_cache()` 的,**隔离缓存目录**

**只交测试文件,万不得已不改 manifest。**
