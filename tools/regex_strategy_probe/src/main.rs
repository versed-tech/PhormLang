// Print the meta-engine strategy regex-automata picks for each capture-heavy
// bench cell. The "using X strategy" debug line (strategy.rs) tells us whether
// rust wraps its Core in ReverseInner/ReverseSuffix/ReverseAnchored/Prefilter,
// and the "using OnePass/lazy DFA/PikeVM for search" trace line tells us which
// engine the Core actually runs. Patterns copied verbatim from
// tools/regex_bench_rs/src/main.rs (byte semantics, same as the Phorm bench).
use regex_automata::meta::Regex;

fn main() {
    env_logger::init();
    let corpus = std::fs::read("bench/corpora/logs_1m.txt").expect("read logs_1m corpus");

    let cells: &[(&str, &str)] = &[
        ("capsfull", r#"([0-9.]+) [^ ]+ ([^ ]+) \[([^\]]+)\] "([A-Z]+) ([^ ]+) ([^"]+)" ([0-9]+) ([0-9]+)"#),
        ("capsapi",  r#"/api/v([0-9]+)/([a-z]+)/([0-9]+)"#),
        ("capserr",  r#""([A-Z]+) (/api/[^ ]+) HTTP/1\.1" (5[0-9][0-9])"#),
        ("rinnermd", r#"([0-9.]+) [^ ]+ ([^ ]+) \[([^\]]+)\] "([A-Z]+) (/api/v[0-9]+/[a-z]+/[0-9]+)"#),
        ("rinnersp", r#"([0-9.]+) [^ ]+ ([^ ]+) \[([^\]]+)\] "([A-Z]+) (/api/[^ ]+) HTTP/1\.1" (5[0-9][0-9])"#),
    ];

    for (name, pat) in cells {
        eprintln!("\n================ CELL {name} ================");
        let re = Regex::new(pat).expect("compile");
        // Trigger a real search so the search-time engine trace fires once.
        let first = re.find(&corpus[..]);
        eprintln!("CELL {name}: first match = {:?}", first.map(|m| (m.start(), m.end())));
    }
}
