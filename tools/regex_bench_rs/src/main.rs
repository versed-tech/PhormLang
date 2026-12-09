// rust-regex throughput harness, mirroring bench/regex/regex_bench.phorm --mode perf.
//
// Same 10 patterns x 4 corpora x iteration counts, same operation (materialize
// every match per iteration, matching native's find_all which returns an
// Array<Captures>), same avg-us/iter reporting. Byte-oriented (regex::bytes) so
// the byte semantics match native and the corpora need no UTF-8 validation.
//
//   cargo run --release            (run from tools/regex_bench_rs; paths are
//                                   resolved relative to the repo root two dirs up)
//
// Output layout matches the Phorm bench so the two can be lined up per cell.
use regex::bytes::RegexBuilder;
use std::time::Instant;

struct Pat {
    label: &'static str,
    // token-safe tag shared with bench/regex/regex_bench.phorm (no spaces / '/' / '[')
    tag: &'static str,
    re: &'static str,
    // flags: subset of "ism"
    flags: &'static str,
    // caps: materialize capture groups (matches native building group slots)
    caps: bool,
}

fn patterns() -> Vec<Pat> {
    vec![
        Pat { label: "literal/the         ", tag: "literal", re: "the",                 flags: "",  caps: false },
        Pat { label: "prefix/https://     ", tag: "prefix",  re: "https?://[^ ]+",      flags: "",  caps: false },
        Pat { label: "class/[A-Za-z]+     ", tag: "class",   re: "[A-Za-z]+",           flags: "",  caps: false },
        Pat { label: "alt/error|warning...", tag: "alt",     re: "error|warning|fatal", flags: "",  caps: false },
        Pat { label: "adv/.*foo.*bar      ", tag: "adv",     re: ".*foo.*bar",          flags: "",  caps: false },
        Pat { label: "small/\\d+-\\d+      ", tag: "small",  re: r"\d+-\d+",           flags: "",  caps: false },
        Pat { label: "caps/(\\w+)-(\\w+)   ", tag: "caps",   re: r"(\w+)-(\w+)",       flags: "",  caps: true  },
        // Capture-heavy extraction (OnePass target) : realistic multi-group
        // access-log field extraction at three match densities.
        Pat { label: "capsfull            ", tag: "capsfull", re: r#"([0-9.]+) [^ ]+ ([^ ]+) \[([^\]]+)\] "([A-Z]+) ([^ ]+) ([^"]+)" ([0-9]+) ([0-9]+)"#, flags: "", caps: true },
        Pat { label: "capsapi             ", tag: "capsapi",  re: r"/api/v([0-9]+)/([a-z]+)/([0-9]+)", flags: "", caps: true },
        Pat { label: "capserr             ", tag: "capserr",  re: r#""([A-Z]+) (/api/[^ ]+) HTTP/1\.1" (5[0-9][0-9])"#, flags: "", caps: true },
        // ReverseInner probes : leading [0-9.] class (no leading literal) + a
        // rare inner literal -> rust's meta engine picks the reverse-inner
        // strategy (memchr the inner literal, reverse-DFA to start). Two match
        // densities to see how the gap scales with match sparsity.
        Pat { label: "rinnermd            ", tag: "rinnermd", re: r#"([0-9.]+) [^ ]+ ([^ ]+) \[([^\]]+)\] "([A-Z]+) (/api/v[0-9]+/[a-z]+/[0-9]+)"#, flags: "", caps: true },
        Pat { label: "rinnersp            ", tag: "rinnersp", re: r#"([0-9.]+) [^ ]+ ([^ ]+) \[([^\]]+)\] "([A-Z]+) (/api/[^ ]+) HTTP/1\.1" (5[0-9][0-9])"#, flags: "", caps: true },
        Pat { label: "i/the                ", tag: "iflag",  re: "the",                flags: "i", caps: false },
        Pat { label: "s/.*foo.*bar         ", tag: "sflag",  re: ".*foo.*bar",         flags: "s", caps: false },
        Pat { label: "m/^error             ", tag: "manchor",re: "^error",             flags: "m", caps: false },
    ]
}

fn corpora() -> Vec<(&'static str, &'static str, &'static str, u32)> {
    // (label, tag, path relative to repo root, iterations for the human --perf run)
    vec![
        ("sherlock 50 KB", "sh50k", "bench/corpora/sherlock_50k.txt", 20),
        ("sherlock 1 MB",  "sh1m",  "bench/corpora/sherlock_1m.txt",   3),
        ("logs 50 KB",     "lg50k", "bench/corpora/logs_50k.txt",     20),
        ("logs 1 MB",      "lg1m",  "bench/corpora/logs_1m.txt",       3),
    ]
}

// Steady-state MIN over `reps` timed iterations (mirrors the phorm --emit side
// and bench/harness.phorm report_min).
fn cell_min_us(re: &regex::bytes::Regex, corpus: &[u8], caps: bool, reps: u32) -> f64 {
    // warm
    if caps { let _v: Vec<_> = re.captures_iter(corpus).collect(); }
    else    { let _v: Vec<_> = re.find_iter(corpus).collect(); }
    let mut best = f64::MAX;
    for _ in 0..reps {
        let t0 = Instant::now();
        let n = if caps { re.captures_iter(corpus).collect::<Vec<_>>().len() }
                else    { re.find_iter(corpus).collect::<Vec<_>>().len() };
        std::hint::black_box(n);
        let us = t0.elapsed().as_nanos() as f64 / 1000.0;
        if us < best { best = us; }
    }
    best
}

fn build(p: &Pat) -> regex::bytes::Regex {
    RegexBuilder::new(p.re)
        .case_insensitive(p.flags.contains('i'))
        .dot_matches_new_line(p.flags.contains('s'))
        .multi_line(p.flags.contains('m'))
        .build()
        .expect("compile")
}

fn main() {
    // Enable regex-automata strategy logging (RUST_LOG=regex_automata=debug) so we
    // can see which internal engine rust picks per pattern (Core / ReverseInner /
    // OnePass / prefilter). No-op unless RUST_LOG is set.
    let _ = env_logger::try_init();
    // Resolve repo root: this tool lives at tools/regex_bench_rs, so ../../ .
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent().unwrap().parent().unwrap().to_path_buf();
    let emit = std::env::args().any(|a| a == "--emit");

    if emit {
        // Hardened contract : per cell, print the steady-state MIN as a
        // BENCHRESULT rust.<pat>.<corpus> line for regex_bench_driver.phorm.
        // reps match the phorm --emit side (30 for 50KB, 12 for 1MB).
        for (_clabel, ctag, cpath, _it) in corpora() {
            let corpus = match std::fs::read(root.join(cpath)) { Ok(b) => b, Err(_) => continue };
            let reps: u32 = if corpus.len() > 200_000 { 12 } else { 30 };
            for p in patterns() {
                let re = build(&p);
                let us = cell_min_us(&re, &corpus, p.caps, reps);
                println!("BENCHRESULT rust.{}.{} {:.3} us", p.tag, ctag, us);
            }
        }
        return;
    }

    // memchr microbench : the exact candidate-enumeration loop scripts/repro/
    // memchr_only.phorm runs, but with the `memchr` crate (what regex-automata's
    // prefilter uses). Isolates rust's per-call memchr cost vs phorm's
    // _simd_memchr for a 1-byte prefilter (capserr's `"`) over logs_1m.
    if std::env::args().any(|a| a == "--memchr") {
        let corpus = std::fs::read(root.join("bench/corpora/logs_1m.txt")).expect("read logs_1m");
        let n = corpus.len();
        let reps = 40u32;
        let mut best = f64::MAX;
        let mut cnt = 0u64;
        for _ in 0..reps {
            let t0 = Instant::now();
            let mut pos = 0usize;
            let mut c = 0u64;
            while pos < n {
                match memchr::memchr(b'"', std::hint::black_box(&corpus[pos..])) {
                    Some(off) => { pos += off + 1; c += 1; }
                    None => break,
                }
            }
            std::hint::black_box(c);
            let us = t0.elapsed().as_nanos() as f64 / 1000.0;
            if us < best { best = us; }
            cnt = c;
        }
        println!("memchr-only over '\"' : min {:.1} us ({} candidates)", best, cnt);
        return;
    }

    // Strategy probe : build + run capsapi captures_iter so RUST_LOG shows the
    // meta engine's ACTUAL chosen strategy + prefilter (NOT an assumed memmem).
    if std::env::args().any(|a| a == "--strat") {
        let corpus = std::fs::read(root.join("bench/corpora/logs_1m.txt")).expect("read logs_1m");
        let re = RegexBuilder::new(r"/api/v([0-9]+)/([a-z]+)/([0-9]+)").build().expect("compile");
        let n = re.captures_iter(&corpus).collect::<Vec<_>>().len();
        println!("capsapi matches = {}", n);
        return;
    }

    // memmem-only over "/api/v" (capsapi's prefilter) : rust's memchr::memmem
    // throughput vs phorm's _scan_prefilter_needle, to attribute the capsapi gap.
    if std::env::args().any(|a| a == "--memmem") {
        use memchr::memmem;
        // sherlock_1m : "/api/v" is ABSENT -> pure zero-hit scan throughput
        // (no candidate-verify interruptions), the exact capsapi slow case.
        let corpus = std::fs::read(root.join("bench/corpora/sherlock_1m.txt")).expect("read sherlock_1m");
        let full = corpus.len();
        let needle = b"/api/v";
        let finder = memmem::Finder::new(needle);
        let reps = 4000u32;
        for &n in &[65536usize, 262144, full] {
            let mut best = f64::MAX;
            for _ in 0..reps {
                let t0 = Instant::now();
                let mut pos = 0usize;
                let mut c = 0u64;
                while pos < n {
                    match finder.find(std::hint::black_box(&corpus[pos..n])) {
                        Some(off) => { pos += off + needle.len(); c += 1; }
                        None => break,
                    }
                }
                std::hint::black_box(c);
                let us = t0.elapsed().as_nanos() as f64 / 1000.0;
                if us < best { best = us; }
            }
            println!("memmem \"/api/v\" n={:<8} min {:.2} us   {:.5} us/KB", n, best, best / (n as f64 / 1024.0));
        }
        return;
    }

    // Count the lazy-DFA transitions rust takes for capserr with the memchr('"')
    // prefilter -- the SAME core strategy rust's meta engine picks -- so we can
    // compare against phorm's measured 221,955 DFA byte-steps. If this is ~222K,
    // the gap vs phorm is per-step cost (codegen), not step count (algorithmic).
    if std::env::args().any(|a| a == "--dfacount") {
        use regex_automata::{hybrid::dfa::DFA, Input};
        let corpus = std::fs::read(root.join("bench/corpora/logs_1m.txt")).expect("read logs_1m");
        let n = corpus.len();
        let dfa = DFA::new(r#""([A-Z]+) (/api/[^ ]+) HTTP/1\.1" (5[0-9][0-9])"#).expect("dfa");
        let mut cache = dfa.create_cache();
        let input = Input::new(&corpus[..]);
        let start = dfa.start_state_forward(&mut cache, &input).expect("start");
        let mut sid = start;
        let (mut steps, mut memchrs, mut matches) = (0u64, 0u64, 0u64);
        let mut pos = 0usize;
        while pos < n {
            if sid == start {
                match memchr::memchr(b'"', &corpus[pos..]) {
                    Some(off) => { pos += off; memchrs += 1; }
                    None => break,
                }
            }
            sid = dfa.next_state(&mut cache, sid, corpus[pos]).expect("next");
            steps += 1;
            pos += 1;
            if sid.is_match() { matches += 1; sid = start; }
            else if sid.is_dead() { sid = start; }
        }
        println!("dfacount (logs_1m): steps={} memchrs={} matches={} steps/corpus={:.4}",
                 steps, memchrs, matches, steps as f64 / n as f64);
        return;
    }

    // Isolation mode : run ONLY /the/.find_iter on sherlock_1m in a long loop,
    // so a profiler/debugger (cdb, dumpbin, attach-sampling) can see exactly
    // which internal memchr/memmem/packedpair loop the regex engine picks for a
    // given literal -- used to compare rust's hot path against native's.
    if std::env::args().any(|a| a == "--theonly") {
        let corpus = std::fs::read(root.join("bench/corpora/sherlock_1m.txt")).expect("read sherlock_1m");
        let re = RegexBuilder::new("the").build().expect("compile");
        let mut hits: u64 = 0;
        for _ in 0..4000 {
            let v: Vec<_> = re.find_iter(&corpus).collect();
            hits += v.len() as u64;
        }
        println!("theonly hits/iter = {}", hits / 4000);
        return;
    }

    // Isolation mode : run ONLY /^error/m .find_iter on sherlock_1m in a long
    // loop, so a debugger can disassemble exactly which internal scan (memmem
    // packedpair on "error" vs \n-accelerated DFA vs memchr) the meta engine
    // drives for a multiline-anchored literal -- compare vs native's \nerror
    // 2-byte-pair scan.
    if std::env::args().any(|a| a == "--manchoronly") {
        let corpus = std::fs::read(root.join("bench/corpora/sherlock_1m.txt")).expect("read sherlock_1m");
        let re = RegexBuilder::new("^error").multi_line(true).build().expect("compile");
        let mut hits: u64 = 0;
        for _ in 0..4000 {
            let v: Vec<_> = re.find_iter(&corpus).collect();
            hits += v.len() as u64;
        }
        println!("manchoronly hits/iter = {}", hits / 4000);
        return;
    }

    // Isolation mode : capsapi /api/v.../ captures_iter on sherlock_1m (0 matches)
    // in a long loop, so a debugger can see exactly which scan rust drives for a
    // literal-prefix grouped pattern whose prefix is ABSENT from the haystack --
    // is it memmem's 2-byte packed pair, or the DFA's single-byte memchr('/')?
    if std::env::args().any(|a| a == "--apiscan") {
        let corpus = std::fs::read(root.join("bench/corpora/sherlock_1m.txt")).expect("read sherlock_1m");
        let re = RegexBuilder::new(r"/api/v([0-9]+)/([a-z]+)/([0-9]+)").build().expect("compile");
        let mut hits: u64 = 0;
        for _ in 0..6000 {
            let v: Vec<_> = re.captures_iter(&corpus).collect();
            hits += v.len() as u64;
        }
        println!("apiscan hits/iter = {}", hits / 6000);
        return;
    }

    // Sensitive scan-throughput mode (mirrors bench/regex/regex_bench.phorm --scan).
    // High-rep GB/s over an L2/L3-resident 1 MB buffer : the single-scan --emit
    // min is timer/jitter-bound, this aggregates ~2 GB of work for a sub-1%
    // stable number. `pure` = absent needle (zero candidates), `the` = sparse.
    if std::env::args().any(|a| a == "--scan") {
        let reps: u32 = 2000;
        let cpath = "bench/corpora/logs_1m.txt";
        let corpus = std::fs::read(root.join(cpath)).expect("read logs_1m");
        let tiny: Vec<u8> = b"the quick brown fox jumps over lazy!".to_vec();  // 36 bytes
        // (label, needle, corpus, bytes-for-GB/s) ; `tiny` isolates per-call overhead.
        let cells: [(&str, &str, &[u8]); 3] = [
            ("tiny", "QZXJV", &tiny),
            ("pure", "QZXJV", &corpus),
            ("the ", "the",   &corpus),
        ];
        println!("-- scan throughput : logs_1m ({} bytes) x {} reps --", corpus.len(), reps);
        for (label, pat, hay) in cells {
            let nbytes = hay.len() as f64;
            let re = RegexBuilder::new(pat).build().expect("compile");
            let _w: Vec<_> = re.find_iter(hay).collect(); // warm
            let mut hits: u64 = 0;
            let mut best = f64::MAX;
            let t0 = Instant::now();
            for _ in 0..reps {
                let c0 = Instant::now();
                let v: Vec<_> = re.find_iter(hay).collect();
                let c = c0.elapsed().as_nanos() as f64 / 1000.0;
                if c < best { best = c; }
                hits += v.len() as u64;
            }
            let us = t0.elapsed().as_nanos() as f64 / 1000.0;
            let gbps = (nbytes * reps as f64) / us / 1000.0;
            println!("SCAN {} : rust mean {:.4} us ({:.3} GB/s) min {:.4} us ({} hits)",
                     label, us / reps as f64, gbps, best, hits / reps as u64);
        }
        return;
    }

    // Phase breakdown for capserr, WITHIN rust's own harness: find_iter = memchr
    // + DFA to match bounds (no capture slots) ; captures_iter = + capture
    // extraction. captures - find isolates rust's capture cost ; find vs --memchr
    // isolates rust's DFA-stepping cost. WARNING: these are rust-Instant timings --
    // do NOT compare them against a phorm-side repro's numbers (different harness
    // inflates the delta ~2x). For apples-to-apples native-vs-rust, use
    // bench/regex/regex_bench_driver.phorm, which times both engines identically.
    if std::env::args().any(|a| a == "--phases") {
        let corpus = std::fs::read(root.join("bench/corpora/logs_1m.txt")).expect("read logs_1m");
        let re = RegexBuilder::new(r#""([A-Z]+) (/api/[^ ]+) HTTP/1\.1" (5[0-9][0-9])"#)
            .build().expect("compile");
        let reps = 200u32;
        // Materialize with .collect::<Vec<_>>().len() EXACTLY like cell_min_us (the
        // op the driver times) -- NOT .count() -- so find_iter/captures_iter each
        // include the per-match Vec allocation. .count() would drop the alloc, and
        // the per-match alloc is precisely part of the capture cost we want.
        let _w: Vec<_> = re.captures_iter(&corpus).collect(); // warm
        let mut best_find = f64::MAX; let mut nf = 0usize;
        for _ in 0..reps {
            let t0 = Instant::now();
            let c = re.find_iter(&corpus).collect::<Vec<_>>().len();
            std::hint::black_box(c);
            let us = t0.elapsed().as_nanos() as f64 / 1000.0;
            if us < best_find { best_find = us; }
            nf = c;
        }
        let mut best_caps = f64::MAX; let mut nc = 0usize;
        for _ in 0..reps {
            let t0 = Instant::now();
            let c = re.captures_iter(&corpus).collect::<Vec<_>>().len();
            std::hint::black_box(c);
            let us = t0.elapsed().as_nanos() as f64 / 1000.0;
            if us < best_caps { best_caps = us; }
            nc = c;
        }
        println!("capserr phases (logs_1m):");
        println!("  find_iter (memchr+DFA, bounds only) : min {:.1} us ({} matches)", best_find, nf);
        println!("  captures_iter (+capture)            : min {:.1} us ({} matches)", best_caps, nc);
        println!("  -> capture cost = {:.1} us", best_caps - best_find);
        return;
    }

    if std::env::args().any(|a| a == "--phases-api") {
        // capsapi counterpart to --phases : the leading-literal (`/api/v`) prefilter
        // pattern, so find_iter isolates prefilter memmem + DFA bounds-scan and the
        // delta to captures_iter is the capture (slot-fill + per-match Vec alloc) cost.
        let corpus = std::fs::read(root.join("bench/corpora/logs_1m.txt")).expect("read logs_1m");
        let re = RegexBuilder::new(r#"/api/v([0-9]+)/([a-z]+)/([0-9]+)"#)
            .build().expect("compile");
        let reps = 200u32;
        let _w: Vec<_> = re.captures_iter(&corpus).collect(); // warm
        let mut best_find = f64::MAX; let mut nf = 0usize;
        for _ in 0..reps {
            let t0 = Instant::now();
            let c = re.find_iter(&corpus).collect::<Vec<_>>().len();
            std::hint::black_box(c);
            let us = t0.elapsed().as_nanos() as f64 / 1000.0;
            if us < best_find { best_find = us; }
            nf = c;
        }
        let mut best_caps = f64::MAX; let mut nc = 0usize;
        for _ in 0..reps {
            let t0 = Instant::now();
            let c = re.captures_iter(&corpus).collect::<Vec<_>>().len();
            std::hint::black_box(c);
            let us = t0.elapsed().as_nanos() as f64 / 1000.0;
            if us < best_caps { best_caps = us; }
            nc = c;
        }
        println!("capsapi phases (logs_1m):");
        println!("  find_iter (memmem+DFA, bounds only) : min {:.1} us ({} matches)", best_find, nf);
        println!("  captures_iter (+capture)            : min {:.1} us ({} matches)", best_caps, nc);
        println!("  -> capture cost = {:.1} us", best_caps - best_find);
        return;
    }

    if std::env::args().any(|a| a == "--alloc-api") {
        // A/B for rust's per-match capture ALLOC+FREE, the counterpart to phorm's
        // pool toggle. A = captures_iter().collect() then drop (each match clones a
        // slots Vec, freed on drop -- the bench path). B = reuse ONE
        // CaptureLocations via captures_read_at (zero per-match alloc). A-B = rust's
        // per-match alloc+free cost. Teardown (drop) is INSIDE the timed region,
        // matching the phorm measurement.
        let corpus = std::fs::read(root.join("bench/corpora/logs_1m.txt")).expect("read logs_1m");
        let re = RegexBuilder::new(r#"/api/v([0-9]+)/([a-z]+)/([0-9]+)"#)
            .build().expect("compile");
        let reps = 200u32;
        let _w: Vec<_> = re.captures_iter(&corpus).collect(); // warm

        let mut best_collect = f64::MAX; let mut nc = 0usize;
        for _ in 0..reps {
            let t0 = Instant::now();
            let v: Vec<_> = re.captures_iter(&corpus).collect();   // per-match clone (alloc)
            let c = v.len();
            std::hint::black_box(&v);
            drop(v);                                               // per-match free, timed
            let us = t0.elapsed().as_nanos() as f64 / 1000.0;
            if us < best_collect { best_collect = us; }
            nc = c;
        }

        let mut best_reuse = f64::MAX; let mut nr = 0usize;
        for _ in 0..reps {
            let mut locs = re.capture_locations();                // one buffer, alloc not timed
            let t0 = Instant::now();
            let mut at = 0usize; let mut c = 0usize;
            while at <= corpus.len() {
                match re.captures_read_at(&mut locs, &corpus, at) {
                    Some(m) => { c += 1; at = if m.end() > at { m.end() } else { at + 1 }; }
                    None => break,
                }
            }
            std::hint::black_box(c);
            let us = t0.elapsed().as_nanos() as f64 / 1000.0;
            if us < best_reuse { best_reuse = us; }
            nr = c;
        }

        println!("capsapi alloc A/B (logs_1m):");
        println!("  collect + drop (per-match alloc+free) : min {:.1} us ({} matches)", best_collect, nc);
        println!("  reuse one CaptureLocations (no alloc) : min {:.1} us ({} matches)", best_reuse, nr);
        println!("  => rust per-match ALLOC+FREE cost     = {:.1} us", best_collect - best_reuse);
        return;
    }

    println!("-- regex_bench_rs (rust-regex ; avg us/iter, matches materialized) --");
    for (clabel, _ctag, cpath, iters) in corpora() {
        let full = root.join(cpath);
        let corpus = match std::fs::read(&full) {
            Ok(b) => b,
            Err(e) => { println!("-- {clabel} : cannot read {cpath}: {e}"); continue; }
        };
        println!("-- {clabel} ({cpath}, {} bytes) --", corpus.len());
        for p in patterns() {
            let re = build(&p);
            let mut hits: u64 = 0;
            let t0 = Instant::now();
            for _ in 0..iters {
                if p.caps {
                    let v: Vec<_> = re.captures_iter(&corpus).collect();
                    hits += v.len() as u64;
                } else {
                    let v: Vec<_> = re.find_iter(&corpus).collect();
                    hits += v.len() as u64;
                }
            }
            let us = t0.elapsed().as_micros() as f64 / iters as f64;
            println!("  {} : rust {:.3} us ({} hits)", p.label, us, hits / iters as u64);
        }
    }
}
