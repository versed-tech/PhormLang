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

**Never wait on a plain global.** The compiler may read it once, before the loop, so
`while (g_done == 0) { }` can spin forever after another actor has set `g_done`. A call in the loop
may hide this, not fix it. Wait with `atomic_load_at(&g_done)` against an `atomic_store_at`, or
better, with `wait_for_actor` or a message.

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

## Several kinds of message

An actor that takes more than one kind of message receives an enum, one variant per kind, each
carrying its own data, and dispatches on it with `switch`. A `switch` that misses a variant is a
compile error, so a new kind of message cannot be silently ignored.

```phorm
struct Deposit { string account; int amount; }
enum BankMsg : u8 { deposit(Deposit), report(int), stop }

actor bank() receives BankMsg {
    int balance = 0;
    bool running = true;
    while (running) {
        BankMsg m = receive();
        switch (m) {
            case BankMsg::deposit(d): balance += d.amount;
            case BankMsg::report(tag): print(`report {tag}: balance {balance}`);
            case BankMsg::stop: running = false;
        }
    }
}

actor<bank>* b = spawn(bank);
send(b, BankMsg::deposit(Deposit{"alice", 30}));
send(b, BankMsg::deposit(Deposit{"bob", 12}));
send(b, BankMsg::report(1));          // "report 1: balance 42"
send(b, BankMsg::stop());
wait_for_actor(b, -1);
```

Messages are taken in the order they arrived. What Erlang's selective receive adds to this is
taking a later message that matches a pattern ahead of earlier ones that do not, leaving those in
the mailbox; that has no equivalent here.

## When the program ends

**A program ends when `main` has returned and every actor has ended.** Work an actor still has in
hand is finished, not cut off. It also means that an actor waiting for a message nobody will send
keeps the program running for good, after `main` has returned and with nothing printed:

```phorm
actor logger() receives string {
    while (true) { print(receive()); }      // no way out
}

function main() -> int {
    actor<logger>* log = spawn(logger);
    send(log, "started");
    return 0;                               // the program does not end
}
```

A sleep before the `return` changes nothing. Give each actor a way to end:

- **It knows how much there is to do**, as `summer` above, which takes a count.
- **It is told to stop**: a `stop` message, as `bank` above. It is taken after the messages sent
  before it, so nothing is lost.
- **It gives up waiting**: `receive(&m, 5000)` returns `false` when 5 s pass with no message.
- **It is killed**: `kill(a)`. Its destructors run, and the messages still in its mailbox are
  dropped. A computing actor stops at its next loop head, so follow the kill with
  `wait_for_actor(a, -1)` where its having stopped matters.

`wait_for_actor(a, 5000)` returning `false` means the actor is still there: the wait gave up, not
the actor, and the program will still wait for it at the end. A panic in `main` ends the program
without waiting for actors to finish.

**A sleep is not a signal.** `sleep_ms(50)` after a `spawn` does not mean the actor has started: on
a busy machine it may not have. If the order matters, have the actor say so and wait for that:

```phorm
int g_ready = 0;
actor server() receives int {
    // ... set up ...
    atomic_store_at(&g_ready, 1);
    int job = receive();
}

actor<server>* s = spawn(server);
while (atomic_load_at(&g_ready) == 0) { sleep_ms(1); }
send(s, 7);
```

## Stack size, chosen per spawn and checked at compile time

Each actor runs on a stack of its own, 16 KB unless the spawn asks for more. `spawn<N>` gives that
one actor N KB (4 to 1024); other spawns of the same actor are unaffected, so a heavy instance and
a light one of the same code can live side by side. `PHORM_ACTOR_STACK_KB` changes the default for
every spawn that names no size.

```phorm
actor<summer>* a = spawn<64>(summer, 2);    // this actor gets a 64 KB stack
```

The compiler adds up the stack frames along the deepest chain of calls each actor can make and
compares the total with the smallest stack any of its spawns gives it. Over the stack is an error
and the program is not run; over half of it is a warning. Both print the chain, so the fix
(a bigger `spawn<N>`, or the large local moved to the heap) is named:

```phorm
function checksum(int seed) -> int {
    u8<65536> scratch;              // a 64 KB local buffer
    ...
}
actor worker(int seed) { print(`{checksum(seed)}`); }
actor<worker>* w = spawn(worker, 1);   // the default 16 KB stack
```

```
error: actor worker (16 KB stack) reaches 66032 B along this path:
  worker  65664 B
    string.to_string@i64$actor  96 B
      string._to_string_unsigned@size_t$actor  96 B
        string.string@const char*@size_t  80 B
          thin_array._grow@ThinArray<char>@size_t  96 B
  total = 66032 B > 16384 B budget
  hint: heap-allocate the largest local on that path, or give the actor a
        bigger stack with spawn<N>(...)
```

(`checksum` was inlined into `worker`, so its buffer is counted in `worker`'s frame.) The check
cannot see everything: a recursion has no static bound and is a warning naming a function on the
cycle; a call through a function pointer counts every function that could be its target, so its
finding is at most a warning; a call into C is not counted, and the finding says so. What the
check misses, the runtime still catches: a guard page and a check at each loop head end an
overflowing actor with `ExitReason::StackOverflow`, and the process goes on.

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

A parked actor owns a real stack (16 KB by default, per spawn with `spawn<N>`, of which about 4 KB
is touched here). That stack is what makes it preemptible; tokio's state machine is a few hundred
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
- **Messages in arrival order.** Several kinds of message are an enum dispatched with `switch`
  (above); a later message cannot be taken ahead of earlier ones, as Erlang's selective receive
  can.
- **No links or supervision trees.** Monitoring is one-directional and does not propagate death.
- **No background actors.** The program waits for every actor before it ends (above).
- **One process.** No distributed actors.
- **Not preemptible inside foreign code**, or inside a coroutine created outside an actor.
- **A stack per actor.** About 4 KB live per parked actor, against a few hundred bytes for a
  stackless task. Its size is chosen per spawn (`spawn<N>`) and checked at compile time (above).

## Seeing what the runtime did

| | |
|---|---|
| `PHORM_WORKERS=N` | Worker threads (default half the hardware threads). |
| `spawn<N>(f, args...)` | This actor's stack size in KB (4 to 1024). |
| `PHORM_ACTOR_STACK_KB=N` | The stack size of every spawn that names none (default 16). |
| `--flag actor-stack-check=0` | Turns the compile-time stack check off. |
| `bench/actor_vs_tokio.phorm` | The comparison above: `--workers N --hogs N --affinity HEX --rounds N`. |
| `scripts/actor_preemption_demo.phorm` | Three busy actors taking turns on the workers. |
