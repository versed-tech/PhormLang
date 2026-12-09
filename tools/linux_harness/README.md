# Linux build & POSIX validation

PhormLang's canonical build is the Visual Studio solution (`PhormLang.sln`,
MSBuild) on Windows. This directory is the **Linux side**: the CMake build that
lets us compile and run the real code on Linux (WSL2 works), so we can validate
the POSIX runtime paths the Windows build can never exercise — signal-based fiber
stack-overflow recovery, `mmap` guard pages, `epoll` I/O — against the shipped
sources, not stubs.

It builds the whole tree: `inphorm`, `platphorm`, `objphorm`, `transphorm`, `stubphorm`
and the `phorm` and `conphorm` executables.

## Building

```bash
cmake -S . -B ~/phorm-build -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build ~/phorm-build --target phorm conphorm -j
```

- Backed by the root `CMakeLists.txt` (coexists with the `.sln`; MSBuild ignores
  the CMake file and vice-versa).
- **WSL2 note:** the build tree goes on the native Linux filesystem
  (`~/phorm-build`), NOT under `/mnt/c`: the Windows drive mount can't do the
  Unix permission/link ops CMake needs. Source stays on `/mnt/c`, only artifacts
  move.

## Running the tests

```bash
export PHORM_MODULES_PATH=$PWD/scripts/modules
~/phorm-build/conphorm                                           # the whole suite, one configuration
~/phorm-build/phorm -O2 tools/run_conphorm.phorm --conphorm ~/phorm-build/conphorm --only jito2
                                                                 # one leg of the gate's table (--list prints it)
```

The Linux I/O backend is `epoll` (`platphorm/io_backend_epoll.cpp`); the only part
of the Windows test configurations with no Linux counterpart is the SEH unwinder.

## `compile_probe.sh`

A thin "does this directory compile on Linux?" checker:

```bash
tools/linux_harness/compile_probe.sh transphorm
```

It compiles each `.cpp` with the same flags as the CMake build and reports
pass/fail + a deduped sample of the first failure's errors.
