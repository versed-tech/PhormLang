// Tokio half of the Phorm-actor vs Rust-async comparison.
//
// Emits `BENCHRESULT <tag> <value>` lines, the same contract bench/pipeline.phorm
// already harvests from the C++ kernel harness, so the driver treats both
// languages identically.
//
// The comparison is deliberately SYMMETRIC. Phorm actors are stackful fibers
// preempted at loop heads with cost accounting; tokio tasks are stackless state
// machines that are never preempted. Each design wins something and the harness
// is built to show both directions:
//
//   latency    -- Phorm should win: it can preempt a CPU-bound actor, tokio cannot
//   spawn/mem  -- tokio should win: a state machine is far cheaper than a 16 KB fiber
//   msgthru    -- mailbox/channel cost, no strong prior
//   throughput -- closest to a wash; mostly measures codegen
//
// The `polite` hog exists so the latency result is not a strawman: a tokio task
// that yields periodically is fine, and that is exactly the point. The
// difference is not that tokio cannot be responsive, it is that responsiveness
// is the author's job there and the runtime's job in Phorm.

use std::time::Instant;

// Sampling window for the workload probe. MUST match the Phorm side.
const WINDOW_MS: u64 = 1000;

// Heavy-tail cap, as a multiple of the mean service time. MUST match the Phorm
// side or the two languages run different workloads.
const SERVICE_CLAMP: f64 = 1000.0;

// ---------------------------------------------------------------------------
// Process memory, without pulling in a crate to do it.
// ---------------------------------------------------------------------------

#[cfg(windows)]
#[repr(C)]
struct ProcessMemoryCounters {
    cb: u32,
    page_fault_count: u32,
    peak_working_set_size: usize,
    working_set_size: usize,
    quota_peak_paged_pool_usage: usize,
    quota_paged_pool_usage: usize,
    quota_peak_non_paged_pool_usage: usize,
    quota_non_paged_pool_usage: usize,
    pagefile_usage: usize,
    peak_pagefile_usage: usize,
}

#[cfg(windows)]
extern "system" {
    fn GetCurrentProcess() -> isize;
    fn K32GetProcessMemoryInfo(h: isize, c: *mut ProcessMemoryCounters, cb: u32) -> i32;
}

#[cfg(windows)]
fn working_set_bytes() -> u64 {
    unsafe {
        let mut c: ProcessMemoryCounters = std::mem::zeroed();
        c.cb = std::mem::size_of::<ProcessMemoryCounters>() as u32;
        if K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) == 0 {
            return 0;
        }
        c.working_set_size as u64
    }
}

#[cfg(not(windows))]
fn working_set_bytes() -> u64 {
    // statm field 2 is resident pages.
    let s = match std::fs::read_to_string("/proc/self/statm") {
        Ok(s) => s,
        Err(_) => return 0,
    };
    let pages: u64 = s.split_whitespace().nth(1).and_then(|v| v.parse().ok()).unwrap_or(0);
    pages * 4096
}

fn emit(tag: &str, value: f64) {
    println!("BENCHRESULT {} {:.4}", tag, value);
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx]
}

// A unit of CPU-bound work with a data dependency, so the optimizer cannot
// delete it and it cannot be vectorized into nothing. Mirrors _work_unit on the
// Phorm side instruction-for-instruction in intent.
#[inline(never)]
fn work_unit(x: u32) -> u32 {
    let mut a = x.wrapping_mul(2654435761);
    a ^= a >> 13;
    a = a.wrapping_mul(1597334677);
    a ^= a >> 16;
    a = a.wrapping_add(a << 3);
    a ^= a >> 7;
    a = a.wrapping_mul(2246822519);
    a ^= a >> 11;
    a
}

// ---------------------------------------------------------------------------
// Workload generation
// ---------------------------------------------------------------------------
//
// A fixed-size hog cannot show what preemption is actually worth. Real service
// times vary, and non-preemption hurts in proportion to that variance: under
// uniform work every task blocks the worker equally briefly, while under a
// heavy tail one unlucky job holds it for orders of magnitude longer. Sweeping
// the distribution is what turns "tokio has no preemption" from an assertion
// into a curve.
//
// xorshift64* rather than a crate, and the SAME algorithm and seed as the
// Phorm side, so both languages execute the identical sequence of service
// times. Comparing two schedulers on two different random workloads would
// measure the workloads.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(2685821657736338717)
    }
    // Half-open [0,1), and never exactly 0 -- ln(0) is -inf.
    fn unit(&mut self) -> f64 {
        let v = (self.next_u64() >> 11) as f64 * (1.0 / 9007199254740992.0);
        if v <= 0.0 { 1e-12 } else { v }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Dist {
    Uniform,
    Normal,
    Exponential,
    Pareto,
    Poisson,
}

fn parse_dist(s: &str) -> Dist {
    match s {
        "normal" => Dist::Normal,
        "exponential" | "exp" => Dist::Exponential,
        "pareto" | "heavy" => Dist::Pareto,
        "poisson" => Dist::Poisson,
        _ => Dist::Uniform,
    }
}

// Service time in microseconds, mean-preserving across every distribution so
// the total work is comparable and only its SHAPE changes.
//
// On `Poisson`: a Poisson process is defined by its ARRIVAL counts, and its
// inter-arrival times are exponentially distributed -- the two are the same
// process viewed from different angles. There is no "Poisson service time", so
// this mode keeps service fixed at the mean and draws exponential gaps BETWEEN
// jobs, which is the genuine Poisson arrival process.
fn service_us(d: Dist, mean: f64, rng: &mut Rng) -> f64 {
    match d {
        Dist::Uniform => 2.0 * mean * rng.unit(),
        Dist::Exponential => -mean * rng.unit().ln(),
        Dist::Poisson => mean,
        Dist::Normal => {
            // Box-Muller, sigma = mean/3 so ~99.7% stays positive; clamped.
            let u1 = rng.unit();
            let u2 = rng.unit();
            let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
            let v = mean + z * (mean / 3.0);
            if v < 0.0 { 0.0 } else { v }
        }
        Dist::Pareto => {
            // alpha = 1.5: infinite variance, finite mean. This is the case
            // that punishes a non-preemptive scheduler hardest.
            //
            // CLAMPED at SERVICE_CLAMP x mean. An unclamped alpha=1.5 tail is
            // unbounded, and a single draw of several CPU-seconds makes the
            // sweep run for minutes with the wall time decided by one outlier
            // rather than by the scheduler. The clamp keeps the tail
            // heavy (three orders of magnitude) while making the run bounded
            // and repeatable; it is applied identically on the Phorm side.
            let alpha = 1.5_f64;
            let xm = mean * (alpha - 1.0) / alpha;
            let v = xm * rng.unit().powf(-1.0 / alpha);
            let cap = mean * SERVICE_CLAMP;
            if v > cap { cap } else { v }
        }
    }
}

// Inter-arrival gap in microseconds. Only Poisson has one; every other mode is
// closed-loop (the next job starts when the previous finishes).
//
// The mean is POISSON_GAP_US (1ms), NOT the service mean. Neither runtime can
// express a sub-millisecond sleep: tokio's timer granularity rounds a 50us
// sleep up to ~1ms, and Phorm's sleep_ms(0) does not sleep at all, so at a 50us
// mean the two sides would do completely different things. Putting the arrival
// process at 1ms makes it representable on both sides; POISSON_JOBS keeps the
// run bounded at roughly a second.
const POISSON_GAP_US: f64 = 1000.0;
const POISSON_JOBS: usize = 800;

fn arrival_gap_us(d: Dist, rng: &mut Rng) -> f64 {
    if d == Dist::Poisson { -POISSON_GAP_US * rng.unit().ln() } else { 0.0 }
}

// Work units per microsecond on THIS machine, so a drawn service time can be
// turned into actual CPU work. Calibrated identically on both sides.
fn calibrate_units_per_us() -> f64 {
    let mut acc = 1u32;
    let probe = 200_000u64;
    let t0 = Instant::now();
    for _ in 0..probe {
        acc = work_unit(acc);
    }
    let us = t0.elapsed().as_secs_f64() * 1e6;
    std::hint::black_box(acc);
    if us <= 0.0 { 1.0 } else { probe as f64 / us }
}

fn burn_us(target_us: f64, units_per_us: f64, seed: u32) -> u32 {
    let units = (target_us * units_per_us) as u64;
    let mut acc = seed | 1;
    for _ in 0..units {
        acc = work_unit(acc);
    }
    acc
}

// ---------------------------------------------------------------------------
// Probes
// ---------------------------------------------------------------------------

// Scheduling responsiveness while a CPU-bound task runs.
//
// The pinger measures the gap between its own successive turns. Under a hog
// that never yields, that gap IS the starvation the reduction machinery exists
// to bound.
fn probe_latency(workers: usize, hogs: usize, hog_iters: u64, ping_iters: usize, polite: bool) {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(workers)
        .enable_all()
        .build()
        .unwrap();

    rt.block_on(async move {
        // `hogs` must be >= workers or nothing is contended and every scheduler
        // looks perfect -- measured at 4 workers / 1 hog, tokio and Phorm were
        // indistinguishable because two runnable tasks on four workers never
        // queue behind each other.
        let mut hog_handles = Vec::with_capacity(hogs);
        for _ in 0..hogs {
            hog_handles.push(tokio::spawn(async move {
                let mut acc = 1u32;
                for i in 0..hog_iters {
                    for _ in 0..8 {
                        acc = work_unit(acc);
                    }
                    // RUDE: never yields, so this task owns its worker to the end.
                    // POLITE: the discipline tokio requires by hand -- and the
                    // thing Phorm's compiler does for you at every loop head.
                    if polite && (i & 0x3F) == 0 {
                        tokio::task::yield_now().await;
                    }
                }
                acc
            }));
        }

        // The clock has to start OUTSIDE the responsive task. Measuring gaps
        // between the pinger's own turns cannot see starvation at all: a task
        // that is not running records no samples, so a pinger that only gets
        // scheduled after the hogs finish reports uniformly tiny gaps and the
        // starvation is invisible. Time-to-first-turn and completion time are
        // both measured from a point the starved task does not control.
        let spawned_at = Instant::now();
        let pinger = tokio::spawn(async move {
            let first_turn = spawned_at.elapsed().as_secs_f64() * 1e6;
            let mut gaps: Vec<f64> = Vec::with_capacity(ping_iters);
            let mut last = Instant::now();
            for _ in 0..ping_iters {
                tokio::task::yield_now().await;
                let now = Instant::now();
                gaps.push(now.duration_since(last).as_secs_f64() * 1e6);
                last = now;
            }
            (first_turn, spawned_at.elapsed().as_secs_f64() * 1e6, gaps)
        });

        let (first_turn, completion, mut gaps) = pinger.await.unwrap();
        for h in hog_handles {
            let _ = h.await;
        }
        gaps.sort_by(|a, b| a.partial_cmp(b).unwrap());

        let kind = if polite { "polite" } else { "rude" };
        emit(&format!("tokio.latency.{}.first_turn_us", kind), first_turn);
        emit(&format!("tokio.latency.{}.completion_us", kind), completion);
        emit(&format!("tokio.latency.{}.p99", kind), percentile(&gaps, 0.99));
        emit(&format!("tokio.latency.{}.max", kind), percentile(&gaps, 1.0));
    });
}

// Cost of bringing a task into existence and retiring it.
fn probe_spawn(workers: usize, n: usize) {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(workers)
        .enable_all()
        .build()
        .unwrap();

    rt.block_on(async move {
        let t0 = Instant::now();
        let mut handles = Vec::with_capacity(n);
        for i in 0..n {
            handles.push(tokio::spawn(async move { i }));
        }
        let mut sum = 0usize;
        for h in handles {
            sum += h.await.unwrap();
        }
        let us = t0.elapsed().as_secs_f64() * 1e6;
        std::hint::black_box(sum);
        emit("tokio.spawn.us_per_task", us / n as f64);
        emit("tokio.spawn.total_us", us);
    });
}

// Mailbox throughput: enqueue + deliver + dequeue, one way.
//
// Deliberately NOT a round trip, to match the Phorm side. A true ping-pong
// needs the receiver to know who sent it, which on the Phorm side means a
// message carrying an actor handle; keeping both halves to a one-way drain is
// what makes the two numbers comparable at all.
//
// The channel is bounded so the sender feels backpressure rather than turning
// this into "how fast can one task allocate into an unbounded queue".
fn probe_msgthru(workers: usize, n: usize) {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(workers)
        .enable_all()
        .build()
        .unwrap();

    rt.block_on(async move {
        let (tx, mut rx) = tokio::sync::mpsc::channel::<i64>(1024);

        let drain = tokio::spawn(async move {
            let mut seen = 0u64;
            while let Some(v) = rx.recv().await {
                if v < 0 {
                    break;
                }
                seen += 1;
            }
            seen
        });

        let t0 = Instant::now();
        for i in 0..n {
            tx.send(i as i64).await.unwrap();
        }
        tx.send(-1).await.unwrap();
        let seen = drain.await.unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6;
        std::hint::black_box(seen);
        emit("tokio.msgthru.us_per_message", us / n as f64);
    });
}

// Aggregate work across many concurrent tasks.
fn probe_throughput(workers: usize, tasks: usize, iters: u64) {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(workers)
        .enable_all()
        .build()
        .unwrap();

    rt.block_on(async move {
        let t0 = Instant::now();
        let mut handles = Vec::with_capacity(tasks);
        for _ in 0..tasks {
            handles.push(tokio::spawn(async move {
                let mut acc = 1u32;
                for _ in 0..iters {
                    acc = work_unit(acc);
                }
                acc
            }));
        }
        let mut sink = 0u32;
        for h in handles {
            sink = sink.wrapping_add(h.await.unwrap());
        }
        let us = t0.elapsed().as_secs_f64() * 1e6;
        std::hint::black_box(sink);
        // us per 1000 iterations: LOWER IS BETTER, matching every other metric.
        emit("tokio.throughput.us_per_kiter",
             us / ((tasks as f64 * iters as f64) / 1000.0));
    });
}

// Resident bytes per LIVE parked task. This is the price tokio does not pay:
// a parked task is a state machine, not a stack.
fn probe_mem(workers: usize, n: usize) {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(workers)
        .enable_all()
        .build()
        .unwrap();

    rt.block_on(async move {
        // Settle the allocator before taking the baseline.
        let warm = tokio::spawn(async {});
        let _ = warm.await;
        let before = working_set_bytes();

        // Every task parks on a channel that never fires, so all N are live at
        // the same time -- the number we want is concurrent residency.
        let (tx, _rx) = tokio::sync::broadcast::channel::<u8>(1);
        let mut handles = Vec::with_capacity(n);
        for _ in 0..n {
            let mut sub = tx.subscribe();
            handles.push(tokio::spawn(async move {
                let _ = sub.recv().await;
            }));
        }
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        let after = working_set_bytes();

        let per = if after > before {
            (after - before) as f64 / n as f64
        } else {
            0.0
        };
        emit("tokio.mem.bytes_per_task", per);
        emit("tokio.mem.total_kb", (after.saturating_sub(before)) as f64 / 1024.0);

        drop(tx);
        for h in handles {
            let _ = h.await;
        }
    });
}

// The interesting probe: many worker tasks running jobs whose service times
// come from a distribution, plus one responsive task measuring what it costs to
// share the machine with them.
//
// Unlike `latency`, jobs here are many and short, so the responsive task DOES
// interleave and its turn-gap percentiles are meaningful rather than blind.
// p999 and max are the rows to read: that is where a heavy tail shows up.
fn probe_workload(workers: usize, tasks: usize, jobs: usize, mean_us: f64, dist: Dist,
                  dist_name: &str, polite: bool) {
    let units_per_us = calibrate_units_per_us();
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(workers)
        .enable_all()
        .build()
        .unwrap();

    rt.block_on(async move {
        // Poisson spends most of its time asleep, so it needs far fewer jobs to
        // cover the sampling window than a closed-loop distribution does.
        let jobs = if dist == Dist::Poisson { POISSON_JOBS.min(jobs) } else { jobs };
        let mut handles = Vec::with_capacity(tasks);
        for t in 0..tasks {
            // Per-task stream, seeded by index: deterministic and identical to
            // the Phorm side, and each task gets a different job sequence.
            let mut rng = Rng(0x9E3779B97F4A7C15u64 ^ (t as u64).wrapping_mul(0x1234567));
            handles.push(tokio::spawn(async move {
                let mut acc = 1u32;
                for j in 0..jobs {
                    let d = service_us(dist, mean_us, &mut rng);
                    acc = burn_us(d, units_per_us, acc);
                    let gap = arrival_gap_us(dist, &mut rng);
                    if gap > 0.0 {
                        tokio::time::sleep(std::time::Duration::from_micros(gap as u64)).await;
                    } else if polite && (j & 0x7) == 0 {
                        tokio::task::yield_now().await;
                    }
                }
                acc
            }));
        }

        // WINDOW_MS must match the Phorm side exactly or the two are not
        // sampling the same experiment.
        let spawned_at = Instant::now();
        let pinger = tokio::spawn(async move {
            let mut gaps: Vec<f64> = Vec::with_capacity(4096);
            let mut last = Instant::now();
            let deadline = Instant::now() + std::time::Duration::from_millis(WINDOW_MS);
            while Instant::now() < deadline {
                tokio::task::yield_now().await;
                let now = Instant::now();
                gaps.push(now.duration_since(last).as_secs_f64() * 1e6);
                last = now;
            }
            (spawned_at.elapsed().as_secs_f64() * 1e6, gaps)
        });

        let (_, mut gaps) = pinger.await.unwrap();
        let mut sink = 0u32;
        for h in handles {
            sink = sink.wrapping_add(h.await.unwrap());
        }
        std::hint::black_box(sink);
        gaps.sort_by(|a, b| a.partial_cmp(b).unwrap());

        // The distribution is IN the tag: a round runs every distribution in one
        // pass, so a shared tag would collide in the driver's flat tag store and
        // silently blend five different workloads into one series.
        let k = format!("{}.{}", dist_name, if polite { "polite" } else { "rude" });
        let k = k.as_str();
        // us_per_turn is the HEADLINE, not the percentiles.
        //
        // Percentiles over this sample are blind to what is being measured: a
        // starved task records nothing WHILE starved, so total starvation
        // collapses to one sample and p50 == p99 == p999 == max == that single
        // value. Measured at 40000 jobs, tokio rude returned exactly 1 sample
        // and the driver printed it as four statistics. Mean time BETWEEN turns
        // rises toward the whole window instead, which IS the signal.
        //
        // Expressed as us-per-turn rather than turns-per-ms so LOWER IS BETTER
        // like every other metric, which is what lets the driver push all of
        // them through pipeline's min-within-round + trimmed-mean path.
        // `samples` is still emitted so a degenerate count stays visible.
        let window_us = WINDOW_MS as f64 * 1000.0;
        emit(&format!("tokio.workload.{}.us_per_turn", k),
             if gaps.is_empty() { window_us } else { window_us / gaps.len() as f64 });
        emit(&format!("tokio.workload.{}.p50", k), percentile(&gaps, 0.50));
        emit(&format!("tokio.workload.{}.p99", k), percentile(&gaps, 0.99));
        emit(&format!("tokio.workload.{}.p999", k), percentile(&gaps, 0.999));
        emit(&format!("tokio.workload.{}.max", k), percentile(&gaps, 1.0));
        emit(&format!("tokio.workload.{}.samples", k), gaps.len() as f64);
    });
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let probe = args.get(1).map(|s| s.as_str()).unwrap_or("all");
    let arg = |i: usize, d: u64| -> u64 {
        args.get(i).and_then(|v| v.parse().ok()).unwrap_or(d)
    };

    let workers = arg(2, 4) as usize;

    match probe {
        "latency" => {
            let hogs = arg(3, workers as u64) as usize;
            probe_latency(workers, hogs, arg(4, 40_000), arg(5, 5_000) as usize, false);
            probe_latency(workers, hogs, arg(4, 40_000), arg(5, 5_000) as usize, true);
        }
        "spawn" => probe_spawn(workers, arg(3, 100_000) as usize),
        "msgthru" => probe_msgthru(workers, arg(3, 100_000) as usize),
        "throughput" => probe_throughput(workers, arg(3, 8) as usize, arg(4, 200_000)),
        "mem" => probe_mem(workers, arg(3, 10_000) as usize),
        "workload" => {
            let tasks = arg(3, workers as u64) as usize;
            let jobs = arg(4, 20_000) as usize;
            let mean = arg(5, 50) as f64;
            let name = args.get(6).map(|s| s.as_str()).unwrap_or("uniform").to_string();
            let dist = parse_dist(&name);
            probe_workload(workers, tasks, jobs, mean, dist, &name, false);
            probe_workload(workers, tasks, jobs, mean, dist, &name, true);
        }
        _ => {
            probe_latency(workers, workers, 40_000, 5_000, false);
            probe_latency(workers, workers, 40_000, 5_000, true);
            probe_spawn(workers, 100_000);
            probe_msgthru(workers, 100_000);
            probe_throughput(workers, 8, 200_000);
            probe_mem(workers, 10_000);
        }
    }
}
