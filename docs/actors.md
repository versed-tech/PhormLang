# Actors

An actor is a function running on its own stack, with a mailbox. Actors are scheduled M:N over a
pool of worker threads, and the scheduler can take a worker away from an actor that is computing:
the compiler puts a preemption check at the head of every loop in actor code, so a CPU-bound actor
cannot starve the others. I/O inside an actor is written as ordinary blocking calls; the runtime
parks the actor and lets the worker run another until the I/O completes.

```phorm
actor summer(int count) receives int {
    int total = 0;
    for 0..count : _ { total += receive(); }
    print(`received {total}`);
}

actor<summer>* a = spawn(summer, 3);
send(a, 1); send(a, 2); send(a, 3);
wait_for_actor(a, -1);      // "received 6"
```

**Actors share one heap.** They are Erlang's scheduling and messaging model, not BEAM's process
isolation: a global is shared by every actor and not synchronised. Two actors incrementing one
global lose updates, with no diagnostic. State that more than one actor changes goes behind a
mutex or uses atomics (`atomic`), as it would between threads.

## What an actor can do

- **Spawn, send, receive.** `spawn(f, args...)` starts an actor; `send(a, v)` puts a message in its
  mailbox; `receive()` takes the next one, parking the actor while the mailbox is empty.
- **Messages change owner.** A message of a type that needs cleanup (a string, an array) is moved
  into the mailbox, and the transfer is written: `send(a, move(xs))` gives `xs` up,
  `send(a, clone(xs))` sends a copy, and `send(a, xs)` alone is refused at compile time. So no two
  actors hold one buffer.
- **I/O without callbacks.** `accept`, `io_read`, `io_write` and `connect` park the actor and resume
  it when the operation completes (IOCP on Windows, epoll on Linux). An echo server is a loop that
  reads and writes; [web.md](web.md) builds an HTTP server and a WebSocket server on it.
- **Monitoring and exit reasons.** `monitor(target, closure)` runs the closure when `target` dies,
  with its `ExitReason` (a normal return, a kill, or a crash). A crashed actor runs the destructors
  of everything it owned, so a crash leaks nothing, and the process carries on.

## Preemption

```phorm
actor busy_worker() {
    int count = 0;
    while (count < 1000000) {   // the compiler puts a preemption check here
        count = count + 1;
    }
}
```

The check lets a busy actor be suspended between two iterations without its cooperation. A
coroutine an actor creates is actor code too, and is preempted with it. Foreign calls (`extern`
functions) and coroutines created outside an actor are not: an actor in a long foreign call keeps
its worker until it returns.

## Against Rust's tokio

`bench/actor_vs_tokio.phorm` runs the same workloads on Phorm actors and on tokio tasks (Rust,
`bench/actor_rs`), each on 4 worker threads pinned to 4 cores. tokio's tasks are stackless state
machines that are never preempted, so the two are opposite bets, and the bench is built to show both
sides.

Linux box: AMD Ryzen 9 9950X, workers on CPUs 8-11, 8 rounds. Windows box: Intel Core i7-12650H,
workers on performance cores 0-3, 5 rounds. Each cell is the trimmed mean over rounds; CoV is the
spread across rounds. Lower is better.

**Responsiveness while CPU-bound tasks occupy every worker.** A "hog" is a task that computes in a
loop and never waits. While four of them run, the bench measures how long a fresh task waits for its
first turn, how long a fixed piece of work takes to complete, and the gaps between one task's turns.

| | Linux: Phorm | Linux: tokio | Windows: Phorm | Windows: tokio |
|---|---|---|---|---|
| p99 gap between turns (us) | 0.04 | 1.43 | 0.10 | 1.37 |
| largest gap between turns (us) | 11.3 | 979 | 63 | 1420 |
| completion of the work (us) | 306 | 2493 | 1370 | 4662 |
| first turn (us), CoV | 16.8 (39%) | 74.5 (179%) | 192 (147%) | 1344 (91%) |

The first-turn row varies widely from round to round on both runtimes; read it as a direction, not
a number. tokio can be as responsive as Phorm when the hog yields by hand: with a yield every 64
iterations its largest gap was 11.8 us on Linux and 74 us on Windows. The difference is whose job
the yield is: the author's in tokio, the compiler's in Phorm.

**What a task costs.**

| | Linux: Phorm | Linux: tokio | Windows: Phorm | Windows: tokio |
|---|---|---|---|---|
| spawn (us per task) | 0.80 | 0.34 | 1.59 | 0.85 |
| a live task (bytes) | 4140 | 396 | 4162 | 450 |

A parked actor owns a real stack (16 KB by default, `PHORM_ACTOR_STACK_KB`, of which about 4 KB is
touched here). That stack is what makes it preemptible; tokio's state machine is a few hundred
bytes, ten times less, and cheaper to start.

**Messaging and plain work.**

| | Linux: Phorm | Linux: tokio | Windows: Phorm | Windows: tokio |
|---|---|---|---|---|
| one message (us) | 0.20 | 0.10 | 0.18 | 1.21 |
| work (us per 1000 iterations) | 2.26 | 1.80 | 3.75 | 3.68 |

Messaging comes out the other way round on the two machines: tokio's channel is twice as fast as a
Phorm mailbox on Linux, and six times slower on Windows. The work row is not a scheduler measurement:
it mixes each runtime's overhead with how each compiler compiled the work, and rustc is LLVM.

## Limits

- **No isolation.** Shared heap, unsynchronised globals (above).
- **No selective receive.** `receive()` takes the next message; there is no matching on message
  shape.
- **No links or supervision trees.** Monitoring is one-directional and does not propagate death.
- **One process.** No distributed actors.
- **Not preemptible inside foreign code**, or inside a coroutine created outside an actor.
- **A stack per actor.** About 4 KB live per parked actor, against a few hundred bytes for a
  stackless task.

## Seeing what the runtime did

| | |
|---|---|
| `PHORM_WORKERS=N` | Worker threads (default half the hardware threads). |
| `PHORM_ACTOR_STACK_KB=N` | Each actor's stack size (4 to 1024, default 16). |
| `bench/actor_vs_tokio.phorm` | The comparison above: `--workers N --hogs N --affinity HEX --rounds N`. |
| `scripts/actor_preemption_demo.phorm` | Three busy actors taking turns on the workers. |
