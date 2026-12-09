// Reference oracle for the Phorm native-regex differential corpus
// (`bench/regex/corpus/*.dat`, driven by `bench/regex/regex_bench.phorm`).
//
// rust-regex is a leftmost-first Thompson engine -- the exact match semantics
// `regex_native` targets -- so it is the correct cross-check when deciding
// whether a native-vs-PCRE2 divergence is a real bug. (V8/Node is a
// backtracker whose ECMAScript empty-quantifier rules diverge on degenerate
// cases such as /(|a)*/ -> it must NOT be used as the reference here.)
//
// Reads a Fowler testregex .dat file
//   flags \t pattern \t input \t expected [\t tag]
// runs every `E`-flagged (ERE) case, and prints match spans using the SAME
// find_all enumeration the Phorm harness uses -- leftmost search from `pos`,
// stepping by `me > ms ? me : me + 1` -- rather than `Regex::find_iter`, whose
// trailing-empty-match policy differs from PCRE2 / regex_native.
//
//   cargo run --release -- ../../bench/regex/corpus/stress.dat
//
// `NULL` in the input column is the Fowler sentinel for the empty string.
use regex::Regex;
use std::fs;

fn spans(re: &Regex, s: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let n = s.len();
    let mut pos = 0usize;
    let mut guard = 0;
    while pos <= n {
        match re.find_at(s, pos) {
            Some(m) => {
                let (ms, me) = (m.start(), m.end());
                out.push((ms, me));
                pos = if me > ms { me } else { me + 1 };
            }
            None => break,
        }
        guard += 1;
        if guard > 1_000_000 {
            break;
        }
    }
    out
}

fn main() {
    let path = match std::env::args().nth(1) {
        Some(p) => p,
        None => {
            eprintln!("usage: regex_oracle <file.dat>");
            std::process::exit(2);
        }
    };
    let text = fs::read_to_string(&path).unwrap_or_else(|e| {
        eprintln!("cannot read {path}: {e}");
        std::process::exit(2);
    });
    for line in text.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 3 || !f[0].contains('E') {
            continue;
        }
        // The harness translates a Fowler `i` flag (case-insensitive) to an
        // engine flag for both PCRE2 and native ; mirror it here via (?i).
        let pat = if f[0].contains('i') {
            format!("(?i){}", f[1])
        } else {
            f[1].to_string()
        };
        let inp = if f[2] == "NULL" { "" } else { f[2] };
        match Regex::new(&pat) {
            Ok(re) => {
                let sp = spans(&re, inp);
                let joined: String = sp.iter().map(|(a, b)| format!("({a},{b})")).collect();
                println!("/{}/{} on \"{}\" : {} {}",
                    f[1], if f[0].contains('i') { "i" } else { "" }, f[2], sp.len(), joined);
            }
            Err(_) => println!("/{}/ on \"{}\" : REJECT", f[1], f[2]),
        }
    }
}
