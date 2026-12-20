# Compiler Construction - Post Mid Notes

Course: COSC-3104. These notes follow the 16-week teaching plan from **Week 8 onwards**, with the solved examples from the class notes.

Part 0 covers three Week 7 topics, because the class notes list them under "After Mids".

## Contents

| Part | Week | Topics |
|---|---|---|
| [0](#part-0-automata-carried-over-from-week-7) | 7 | NFA to DFA, RE to DFA (direct method), DFA minimization |
| [1](#part-1-syntax-analysis-week-8) | 8 | Parser, error handling, viable prefix, Chomsky hierarchy, left recursion, left factoring, FIRST and FOLLOW |
| [2](#part-2-ll1-and-shift-reduce-parsing-week-9) | 9 | LL(1) table, predictive parsing, error recovery, shift-reduce, operator precedence |
| [3](#part-3-lr-parsing-and-parser-generators-week-10) | 10 | LR(0), SLR, CLR, LALR, ANTLR, Yacc, Bison |
| [4](#part-4-syntax-directed-translation-week-11) | 11 | SDT, synthesized and inherited attributes, S- and L-attributed |
| [5](#part-5-syntax-trees-and-translation-schemes-week-12) | 12 | Parse tree vs AST, AST with Yacc, left recursion in translation schemes |
| [6](#part-6-intermediate-code-week-13) | 13 | Static checking, DAG, three-address code, quadruples and triples |
| [7](#part-7-basic-blocks-and-optimization-week-14) | 14 | Basic blocks, flow graphs, optimizations |
| [8](#part-8-code-generation-week-15) | 15 | Target machine, instruction selection, simple code generator |
| [9](#part-9-peephole-and-register-allocation-week-16) | 16 | Peephole optimization, instruction selector generator, graph coloring |
| [10](#part-10-quick-revision) | - | One-page revision and practice questions |

**Symbols used:** `ε` = empty string, `$` = end of input, `∪` = union, `∅` = empty set, capital letters = non-terminals, small letters = terminals.

---

# Part 0: Automata carried over from Week 7

## 0.1 NFA to DFA (subset construction)

**Idea:** one DFA state = a *set* of NFA states.

- **ε-closure(s)**: every state reachable from `s` using only ε moves, including `s` itself.
- **move(T, a)**: every state reachable from the set `T` on input `a`.

**Steps**

1. Start state of the DFA = ε-closure(NFA start state).
2. For every DFA state `T` and every input `a`, compute ε-closure(move(T, a)).
3. If the result is a new set, give it a new name.
4. Repeat until no new sets appear.
5. A DFA state is **final** if it contains the NFA's final state.

**Example: `(a|b)*`**

Thompson NFA (start 1, final 8):

```mermaid
flowchart LR
    1((1)) -- ε --> 2((2))
    2 -- ε --> 3((3))
    2 -- ε --> 5((5))
    3 -- a --> 4((4))
    5 -- b --> 6((6))
    4 -- ε --> 7((7))
    6 -- ε --> 7
    7 -- ε --> 2
    7 -- ε --> 8(((8)))
    1 -- ε --> 8
```

| DFA state | NFA states | on a | on b |
|---|---|---|---|
| **A** (start, final) | ε-closure(1) = {1,2,3,5,8} | move = {4} → B | move = {6} → C |
| **B** (final) | ε-closure(4) = {2,3,4,5,7,8} | B | C |
| **C** (final) | ε-closure(6) = {2,3,5,6,7,8} | B | C |

All three states are final because each one contains 8. This makes sense: `(a|b)*` accepts every string, even the empty one.

## 0.2 RE to DFA (direct method)

This goes straight from the regular expression to a DFA, with no NFA in between.

**Steps**

1. Add `#` at the end of the RE and number every symbol (these numbers are *positions*).
2. Draw the syntax tree.
3. Find nullable, firstpos and lastpos for every node.
4. Find followpos for every position.
5. Build the DFA. Start state = firstpos(root). A state is **final** if it contains the position of `#`.

**Rules**

| Node | nullable | firstpos | lastpos |
|---|---|---|---|
| leaf at position i | no | {i} | {i} |
| `c1 \| c2` | c1 or c2 nullable | first(c1) ∪ first(c2) | last(c1) ∪ last(c2) |
| `c1 . c2` | both nullable | first(c1); if c1 is nullable, also first(c2) | last(c2); if c2 is nullable, also last(c1) |
| `c*` | always yes | first(c) | last(c) |

**followpos has only two rules:**

- **Concatenation `c1 . c2`**: for every `i` in lastpos(c1), add firstpos(c2) to followpos(i).
- **Star `c*`**: for every `i` in lastpos(c), add firstpos(c) to followpos(i).

### Example 1: `(a|b)*abb#`

Positions: a=1, b=2, a=3, b=4, b=5, #=6

| Position | Symbol | followpos |
|---|---|---|
| 1 | a | {1,2,3} |
| 2 | b | {1,2,3} |
| 3 | a | {4} |
| 4 | b | {5} |
| 5 | b | {6} |
| 6 | # | ∅ |

Start state = firstpos(root) = {1,2,3}. To move on `a`, take the union of followpos for all the `a` positions in the state. Do the same for `b`.

| State | on a | on b |
|---|---|---|
| **A** = {1,2,3} | f(1) ∪ f(3) = {1,2,3,4} = B | f(2) = {1,2,3} = A |
| **B** = {1,2,3,4} | f(1) ∪ f(3) = B | f(2) ∪ f(4) = {1,2,3,5} = C |
| **C** = {1,2,3,5} | f(1) ∪ f(3) = B | f(2) ∪ f(5) = {1,2,3,6} = D |
| **D** = {1,2,3,6} (final) | f(1) ∪ f(3) = B | f(2) = A |

```mermaid
flowchart LR
    s[ ] --> A((A))
    A -- b --> A
    A -- a --> B((B))
    B -- a --> B
    B -- b --> C((C))
    C -- a --> B
    C -- b --> D(((D)))
    D -- a --> B
    D -- b --> A
    style s fill:none,stroke:none
```

### Example 2: `a(a+b)*ab#`

Here `+` means "or". Positions: a=1, a=2, b=3, a=4, b=5, #=6

| Position | Symbol | followpos |
|---|---|---|
| 1 | a | {2,3,4} |
| 2 | a | {2,3,4} |
| 3 | b | {2,3,4} |
| 4 | a | {5} |
| 5 | b | {6} |
| 6 | # | ∅ |

> **Common mistake:** writing followpos(1) = {1,2,3,4}. Position 1 is *outside* the star, so it can never follow itself. With that mistake the DFA accepts `ab`, but the shortest valid string is `aab`.

| State | on a | on b |
|---|---|---|
| **A** = {1} | f(1) = {2,3,4} = B | ∅ |
| **B** = {2,3,4} | f(2) ∪ f(4) = {2,3,4,5} = C | f(3) = {2,3,4} = B |
| **C** = {2,3,4,5} | f(2) ∪ f(4) = C | f(3) ∪ f(5) = {2,3,4,6} = D |
| **D** = {2,3,4,6} (final) | f(2) ∪ f(4) = C | f(3) = B |

**Check with `aab`:** A → B → C → D, which is final, so it is accepted.

## 0.3 DFA minimization

**Idea:** merge the states that behave the same.

1. Make two groups: final states and non-final states.
2. Two states stay in the same group only if, **for every input**, they go to the same group.
3. Split and repeat until nothing changes.
4. Each remaining group becomes one state.

> Having *one* matching transition is not enough. **All** inputs must lead to the same groups.

**Example** (start A, final C)

| State | 0 | 1 |
|---|---|---|
| →A | B | F |
| B | G | C |
| *C | A | C |
| D | C | G |
| E | H | F |
| F | C | G |
| G | G | E |
| H | G | C |

| Round | Groups |
|---|---|
| 0 | {C} {A,B,D,E,F,G,H} |
| 1 | {C} {A,E,G} {B,H} {D,F} |
| 2 | {C} {A,E} {G} {B,H} {D,F} |
| 3 | no change, so stop |

Why does G leave {A,E,G} in round 2? On 0, A and E go to the group {B,H}, but G goes to itself.

**Minimized table (8 states became 5)**

| State | 0 | 1 |
|---|---|---|
| →AE | BH | DF |
| BH | G | C |
| *C | AE | C |
| DF | C | G |
| G | G | AE |

---

# Part 1: Syntax Analysis (Week 8)

## 1.1 What does a parser do?

The parser takes **tokens** from the lexical analyzer, checks them against the **grammar**, and builds a **parse tree**.

```
source code → [Lexer] → tokens → [Parser] → parse tree → [Semantic analysis]
                                     |
                                 syntax errors
```

| | Top-down | Bottom-up |
|---|---|---|
| Builds the tree | root to leaves | leaves to root |
| Derivation | leftmost | rightmost, in reverse |
| Examples | recursive descent, LL(1) | shift-reduce, SLR, CLR, LALR |
| Left recursion | not allowed | allowed |

## 1.2 Types of errors

| Type | Example | Found by |
|---|---|---|
| Lexical | `int 9abc;` | lexer |
| Syntax | `x = (a + b;` | parser |
| Semantic | `int x = "hello";` | semantic analyzer |
| Logical | `<=` written instead of `<` | usually only by testing |

A good error handler should report errors clearly with their position, recover quickly to find more errors, and not slow down correct programs.

## 1.3 Error recovery strategies

| Strategy | How it works | Good | Bad |
|---|---|---|---|
| **Panic mode** | Skip tokens until a synchronizing token such as `;` or `}` | Simple, never loops forever | May skip a lot of input |
| **Phrase level** | Make a small local fix, such as inserting a missing `;` | Can repair the input | A wrong fix can cause an infinite loop |
| **Error productions** | Add common mistakes to the grammar | Very clear messages | Only handles mistakes you expected |
| **Global correction** | Find the smallest set of changes that makes the program correct | Best result in theory | Too slow in practice |

**Panic mode example:** in `int a b; x = 5;` the parser fails at `b`, skips to `;`, and continues normally from `x = 5;`.

## 1.4 Grammar and derivation

A context-free grammar has four parts: **G = (V, T, P, S)** = non-terminals, terminals, productions, start symbol.

Grammar: `E → E + E | E * E | id`. Two ways to derive `id + id * id`:

```
Leftmost                      Rightmost
E ⇒ E + E                     E ⇒ E + E
  ⇒ id + E                      ⇒ E + E * E
  ⇒ id + E * E                  ⇒ E + E * id
  ⇒ id + id * E                 ⇒ E + id * id
  ⇒ id + id * id                ⇒ id + id * id
```

- **Sentential form:** any string you get while deriving.
- **Ambiguous grammar:** some string has **more than one parse tree**. The grammar above is ambiguous because `id + id * id` can also start with `E ⇒ E * E`.

## 1.5 Handle and viable prefix

- **Handle:** the part of the string that gets replaced (reduced) in this step.
- **Viable prefix:** a prefix of a right sentential form that does **not go past the end of the handle**. It is whatever can correctly be on the stack of a shift-reduce parser.

**Example:** `S → XX`, `X → aX | b`, string `aabb`

| Right sentential form | Handle | Viable prefixes |
|---|---|---|
| `aabb` | first `b` | a, aa, aab |
| `aaXb` | `aX` | a, aa, aaX |
| `aXb` | `aX` | a, aX |
| `Xb` | `b` | X, Xb |
| `XX` | `XX` | X, XX |
| `S` | done | |

(The empty string ε is always a viable prefix too.)

`aabb` is **not** a viable prefix, because it goes past the handle `b`.

**Viable prefix property of a parser:** LL and LR parsers notice an error as soon as the input read so far cannot be the start of any valid program.

## 1.6 Chomsky hierarchy

| Type | Grammar | Rule form | Machine | Use in a compiler |
|---|---|---|---|---|
| 0 | Unrestricted | α → β | Turing machine | - |
| 1 | Context-sensitive | \|α\| ≤ \|β\| | Linear bounded automaton | - |
| 2 | Context-free | A → α | Pushdown automaton | **Parser** |
| 3 | Regular | A → aB or A → a | Finite automaton | **Lexer** |

Type 3 ⊂ Type 2 ⊂ Type 1 ⊂ Type 0

## 1.7 Left recursion

A grammar is left recursive if `A` can derive something that starts with `A` again. A top-down parser would then loop forever.

**Formula**

```
A → Aα | β        becomes        A  → βA'
                                 A' → αA' | ε
```

**Example (immediate)**

```
E → E + T | T         E  → T E'
                      E' → + T E' | ε
T → T * F | F         T  → F T'
                      T' → * F T' | ε
F → ( E ) | id        F  → ( E ) | id
```

**Example (indirect)**

```
S → A a | b
A → A c | S d | ε
```

1. Put S into A: `A → A c | A a d | b d | ε`
2. Now remove the immediate left recursion:

```
S  → A a | b
A  → b d A' | A'
A' → c A' | a d A' | ε
```

## 1.8 Left factoring

Use this when two choices **start the same way**, so the parser cannot decide which one to pick.

```
A → αβ1 | αβ2     becomes     A  → αA'
                              A' → β1 | β2
```

**Example**

```
S → i E t S | i E t S e S | a      (i = if, t = then, e = else)

S  → i E t S S' | a
S' → e S | ε
```

| | Left recursion | Left factoring |
|---|---|---|
| Problem | infinite loop | cannot choose a production |
| Looks like | `A → Aα` | `A → αβ1 \| αβ2` |

## 1.9 FIRST and FOLLOW

**FIRST(X)** = terminals that can appear at the **start** of strings made from X.

1. If X is a terminal, FIRST(X) = {X}.
2. If X → ε, add ε.
3. If X → Y1 Y2 Y3..., add FIRST(Y1) without ε. If Y1 can be ε, also look at Y2, and so on. Add ε only if all of them can be ε.

**FOLLOW(A)** = terminals that can appear **right after** A.

1. Put `$` in FOLLOW(start symbol).
2. For `A → αBβ`, add FIRST(β) without ε to FOLLOW(B).
3. For `A → αB`, or `A → αBβ` where β can be ε, add FOLLOW(A) to FOLLOW(B).

> FOLLOW **never** contains ε.

**Example** (the expression grammar from 1.7)

| Non-terminal | FIRST | FOLLOW |
|---|---|---|
| E | ( , id | ) , `$` |
| E' | + , ε | ) , `$` |
| T | ( , id | + , ) , `$` |
| T' | * , ε | + , ) , `$` |
| F | ( , id | + , * , ) , `$` |

**How FOLLOW(T) was found:**

- T is followed by E', so add FIRST(E') without ε = {+}.
- E' can be ε, so add FOLLOW(E) = { ) , `$` }.

---

# Part 2: LL(1) and Shift-Reduce Parsing (Week 9)

## 2.1 LL(1) grammar

**LL(1)** = read **L**eft to right, **L**eftmost derivation, **1** lookahead token.

For every pair `A → α | β`, the grammar is LL(1) if:

1. FIRST(α) and FIRST(β) have nothing in common.
2. At most one of α and β can derive ε.
3. If β can derive ε, then FIRST(α) and FOLLOW(A) have nothing in common.

**Shortcut:** build the table. If any cell has two entries, the grammar is **not** LL(1). A left-recursive or ambiguous grammar is never LL(1).

## 2.2 Building the LL(1) table

For every production `A → α`:

1. For each terminal `a` in FIRST(α), write `A → α` in M[A, a].
2. If ε is in FIRST(α), write it in M[A, b] for each `b` in FOLLOW(A), including `$`.
3. Empty cells are errors.

| | id | + | * | ( | ) | `$` |
|---|---|---|---|---|---|---|
| **E** | E→TE' | | | E→TE' | | |
| **E'** | | E'→+TE' | | | E'→ε | E'→ε |
| **T** | T→FT' | | | T→FT' | | |
| **T'** | | T'→ε | T'→*FT' | | T'→ε | T'→ε |
| **F** | F→id | | | F→(E) | | |

No cell has two entries, so this grammar **is LL(1)**.

**A grammar that is not LL(1) (dangling else):** `S → iEtSS' | a`, `S' → eS | ε`, `E → b`

FOLLOW(S') = { e , `$` }, so the cell M[S', e] gets both `S' → eS` and `S' → ε`. That is a conflict. In practice we always choose `S' → eS`, so each else matches the nearest if.

## 2.3 Predictive parsing variants

| Recursive predictive parser | Non-recursive (table-driven) parser |
|---|---|
| One function per non-terminal | One parsing table |
| Uses the call stack | Uses its own stack |
| Easy to write by hand | Easy to generate with a tool |

**Recursive version**

```c
void E()      { T(); Eprime(); }
void Eprime() { if (look == '+') { match('+'); T(); Eprime(); } /* else ε */ }
void F() {
    if (look == ID)       match(ID);
    else if (look == '(') { match('('); E(); match(')'); }
    else                  error();
}
```

**Table-driven algorithm**

```
push $, then push the start symbol
repeat
    X = top of stack, a = current input
    if X is a terminal:   if X == a, pop and move ahead, else error
    if X is a non-terminal: if M[X,a] = X → Y1Y2..Yk, pop X and push Yk..Y2Y1
                            else error
until X == $
```

**Trace of `id + id * id`** (top of the stack is on the right)

| Stack | Input | Action |
|---|---|---|
| `$ E` | `id + id * id $` | E → T E' |
| `$ E' T` | `id + id * id $` | T → F T' |
| `$ E' T' F` | `id + id * id $` | F → id |
| `$ E' T' id` | `id + id * id $` | match id |
| `$ E' T'` | `+ id * id $` | T' → ε |
| `$ E'` | `+ id * id $` | E' → + T E' |
| `$ E' T +` | `+ id * id $` | match + |
| `$ E' T` | `id * id $` | T → F T' |
| `$ E' T' F` | `id * id $` | F → id |
| `$ E' T' id` | `id * id $` | match id |
| `$ E' T'` | `* id $` | T' → * F T' |
| `$ E' T' F *` | `* id $` | match * |
| `$ E' T' F` | `id $` | F → id |
| `$ E' T' id` | `id $` | match id |
| `$ E' T'` | `$` | T' → ε |
| `$ E'` | `$` | E' → ε |
| `$` | `$` | **accept** |

## 2.4 Error recovery in predictive parsing

**Panic mode.** Write `synch` in the empty cells M[A, b] where `b` is in FOLLOW(A). Then:

- Cell is **empty**: skip the input token.
- Cell is **synch**: pop the non-terminal (if it is the only one left on the stack, skip the input token instead).
- Terminal on the stack does not match: pop it.

**Example:** the wrong input `) id * + id`

| Stack | Input | Action |
|---|---|---|
| `$ E` | `) id * + id $` | **error**, skip `)` |
| `$ E` | `id * + id $` | E → T E' |
| ... | ... | normal steps |
| `$ E' T' F` | `+ id $` | **error**, M[F, +] = synch, pop F |
| `$ E' T'` | `+ id $` | T' → ε |
| ... | ... | normal steps until the end |

Both errors were found in one run.

**Phrase level:** put a pointer to an error routine in the empty cells, for example "insert a missing operand".

**Error productions:** add a rule such as `E → E E` with the message "missing operator".

## 2.5 Bottom-up (shift-reduce) parsing

Start from the input and **reduce** until only the start symbol is left.

| Action | Meaning |
|---|---|
| **Shift** | push the next token on the stack |
| **Reduce** | replace the handle on top of the stack by the left side of its production |
| **Accept** | finished successfully |
| **Error** | no valid move |

**Example:** `E → E + T | T`, `T → T * F | F`, `F → id`, input `id * id`

| Stack | Input | Action |
|---|---|---|
| `$` | `id * id $` | shift |
| `$ id` | `* id $` | reduce F → id |
| `$ F` | `* id $` | reduce T → F |
| `$ T` | `* id $` | shift |
| `$ T *` | `id $` | shift |
| `$ T * id` | `$` | reduce F → id |
| `$ T * F` | `$` | reduce T → T * F |
| `$ T` | `$` | reduce E → T |
| `$ E` | `$` | **accept** |

**Conflicts**

- **Shift-reduce:** both shift and reduce are possible (example: dangling else).
- **Reduce-reduce:** two different reductions are possible (example: `A → c` and `B → c`).

## 2.6 Operator-precedence parsing

This works only for an **operator grammar**: no ε on a right side, and no two non-terminals next to each other.

| Relation | Meaning | Action |
|---|---|---|
| a ⋖ b | a has lower precedence than b | shift |
| a ≐ b | same handle, like `(` and `)` | shift |
| a ⋗ b | a has higher precedence than b | reduce |

Grammar: `E → E + E | E * E | id`. Rows = top terminal on the stack, columns = input.

| | id | + | * | `$` |
|---|---|---|---|---|
| **id** | | ⋗ | ⋗ | ⋗ |
| **+** | ⋖ | ⋗ | ⋖ | ⋗ |
| **\*** | ⋖ | ⋗ | ⋗ | ⋗ |
| **`$`** | ⋖ | ⋖ | ⋖ | accept |

`+ ⋖ *` because `*` is stronger. `+ ⋗ +` because `+` is left associative.

| Stack | Input | Relation | Action |
|---|---|---|---|
| `$` | `id + id * id $` | `$` ⋖ id | shift |
| `$ id` | `+ id * id $` | id ⋗ + | reduce E → id |
| `$ E` | `+ id * id $` | `$` ⋖ + | shift |
| `$ E +` | `id * id $` | + ⋖ id | shift |
| `$ E + id` | `* id $` | id ⋗ * | reduce E → id |
| `$ E + E` | `* id $` | + ⋖ * | shift |
| `$ E + E *` | `id $` | * ⋖ id | shift |
| `$ E + E * id` | `$` | id ⋗ `$` | reduce E → id |
| `$ E + E * E` | `$` | * ⋗ `$` | reduce E → E * E |
| `$ E + E` | `$` | + ⋗ `$` | reduce E → E + E |
| `$ E` | `$` | | **accept** |

**Advantage:** simple and fast. **Disadvantage:** small class of grammars, and it is hard to handle an operator with two meanings, such as unary and binary minus.

---

# Part 3: LR Parsing and Parser Generators (Week 10)

## 3.1 What is LR?

**LR(k)** = read **L**eft to right, **R**ightmost derivation in reverse, **k** lookahead tokens.

**Why use it?** It covers almost all programming languages, accepts more grammars than LL, needs no backtracking, and finds errors as early as possible. The tables are too big to make by hand, so we use tools.

Every LR parser has the same driver program. Only the **table** is different.

- **ACTION** part (terminals): shift, reduce, accept, error
- **GOTO** part (non-terminals): the next state after a reduce

## 3.2 LR(0) items

A **dot** shows how much of a production we have seen.

```
X → .aX     nothing seen yet
X → a.X     seen a, waiting for X
X → aX.     everything seen, ready to reduce
```

- **Closure:** if the dot is before a non-terminal, add all productions of that non-terminal with the dot at the start.
- **Goto(I, X):** move the dot over X, then take the closure.
- **Augmented grammar:** add `S' → S`, so the parser knows when to accept.

We will use one grammar for everything:

```
0) S' → S     1) S → X X     2) X → a X     3) X → b
```

| State | Items | Moves |
|---|---|---|
| I0 | S'→.S, S→.XX, X→.aX, X→.b | S: I1, X: I2, a: I3, b: I4 |
| I1 | S'→S. | accept |
| I2 | S→X.X, X→.aX, X→.b | X: I5, a: I3, b: I4 |
| I3 | X→a.X, X→.aX, X→.b | X: I6, a: I3, b: I4 |
| I4 | X→b. | |
| I5 | S→XX. | |
| I6 | X→aX. | |

## 3.3 SLR(1) parser

**SLR = Simple LR.** Uses LR(0) items, and writes a reduce only under **FOLLOW(left side)**.

**Steps:** augment the grammar → LR(0) items → FOLLOW sets → fill the table.

1. Dot before terminal `a`, moving to state j: ACTION = **sj** (shift).
2. Item `A → α.` complete: ACTION = **r(production number)** under every terminal in FOLLOW(A).
3. `S' → S.`: ACTION under `$` = **accept**.
4. Move on a non-terminal: write the state in GOTO.

FOLLOW(S) = { `$` }, FOLLOW(X) = { a , b , `$` }

| State | a | b | `$` | S | X |
|---|---|---|---|---|---|
| 0 | s3 | s4 | | 1 | 2 |
| 1 | | | accept | | |
| 2 | s3 | s4 | | | 5 |
| 3 | s3 | s4 | | | 6 |
| 4 | r3 | r3 | r3 | | |
| 5 | | | r1 | | |
| 6 | r2 | r2 | r2 | | |

**Trace of `aabb`**

| Stack | Input | Action |
|---|---|---|
| `0` | `a a b b $` | s3 |
| `0 a 3` | `a b b $` | s3 |
| `0 a 3 a 3` | `b b $` | s4 |
| `0 a 3 a 3 b 4` | `b $` | r3: X → b |
| `0 a 3 a 3 X 6` | `b $` | r2: X → aX |
| `0 a 3 X 6` | `b $` | r2: X → aX |
| `0 X 2` | `b $` | s4 |
| `0 X 2 b 4` | `$` | r3: X → b |
| `0 X 2 X 5` | `$` | r1: S → XX |
| `0 S 1` | `$` | **accept** |

**How to reduce:** pop the right side (symbols and their states), look at the state now on top, push the left side, then push GOTO[that state, left side].

Notice that without the state numbers, the stack always holds a **viable prefix**, the same ones as in section 1.5.

## 3.4 CLR(1) parser

**CLR = Canonical LR.** Uses LR(1) items: an LR(0) item **plus a lookahead**. It reduces only on that exact lookahead, so it is more precise than SLR.

**Lookahead rule:** for the item `[A → α.Bβ, a]`, add `[B → .γ, b]` for every `b` in FIRST(βa).

| State | Items (after the comma: lookahead) | Moves |
|---|---|---|
| I0 | S'→.S, `$` ; S→.XX, `$` ; X→.aX, a/b ; X→.b, a/b | S: I1, X: I2, a: I3, b: I4 |
| I1 | S'→S., `$` | accept |
| I2 | S→X.X, `$` ; X→.aX, `$` ; X→.b, `$` | X: I5, a: I6, b: I7 |
| I3 | X→a.X, a/b ; X→.aX, a/b ; X→.b, a/b | X: I8, a: I3, b: I4 |
| I4 | X→b., a/b | |
| I5 | S→XX., `$` | |
| I6 | X→a.X, `$` ; X→.aX, `$` ; X→.b, `$` | X: I9, a: I6, b: I7 |
| I7 | X→b., `$` | |
| I8 | X→aX., a/b | |
| I9 | X→aX., `$` | |

| State | a | b | `$` | S | X |
|---|---|---|---|---|---|
| 0 | s3 | s4 | | 1 | 2 |
| 1 | | | accept | | |
| 2 | s6 | s7 | | | 5 |
| 3 | s3 | s4 | | | 8 |
| 4 | r3 | r3 | | | |
| 5 | | | r1 | | |
| 6 | s6 | s7 | | | 9 |
| 7 | | | r3 | | |
| 8 | r2 | r2 | | | |
| 9 | | | r2 | | |

## 3.5 LALR(1) parser

**LALR = Look-Ahead LR.** Take the CLR states and **merge those with the same items but different lookaheads**.

- I3 + I6 = **I36**, I4 + I7 = **I47**, I8 + I9 = **I89**

| State | a | b | `$` | S | X |
|---|---|---|---|---|---|
| 0 | s36 | s47 | | 1 | 2 |
| 1 | | | accept | | |
| 2 | s36 | s47 | | | 5 |
| 36 | s36 | s47 | | | 89 |
| 47 | r3 | r3 | r3 | | |
| 5 | | | r1 | | |
| 89 | r2 | r2 | r2 | | |

10 states became 7, the same number as SLR.

**Remember:** merging can create a new **reduce-reduce** conflict, but never a new shift-reduce conflict.

## 3.6 Grammars that separate the parsers

**LALR but not SLR**

```
1) S → L = R    2) S → R    3) L → * R    4) L → id    5) R → L
```

One LR(0) state contains `S → L.=R` and `R → L.`

- On `=`, the first item says **shift**.
- `=` is in FOLLOW(R), so SLR also says **reduce**. This is a conflict.
- In CLR and LALR the lookahead of `R → L.` in this state is only `$`, so there is no conflict.

**CLR but not LALR**

```
S → a A d | b B d | a B e | b A e
A → c
B → c
```

| CLR state | Items |
|---|---|
| after `a c` | A → c. , d and B → c. , e |
| after `b c` | A → c. , e and B → c. , d |

Merging them gives `A → c.` with d/e and `B → c.` with d/e, which is a **reduce-reduce conflict**.

## 3.7 Comparison

| | SLR(1) | LALR(1) | CLR(1) |
|---|---|---|---|
| Items | LR(0) | LR(1), merged | LR(1) |
| Reduce on | FOLLOW(A) | merged lookaheads | exact lookaheads |
| Number of states | small | same as SLR | large |
| Power | lowest | middle | highest |
| Used in | teaching | Yacc, Bison | rarely, big tables |

**Power:** LR(0) < SLR(1) < LALR(1) < CLR(1)

## 3.8 Yacc, Bison and ANTLR

A **parser generator** takes a grammar and writes the parser code for you.

| | Yacc | Bison | ANTLR |
|---|---|---|---|
| Method | LALR(1), bottom-up | LALR(1) by default, bottom-up | LL-based, top-down |
| Lexer | separate (Lex) | separate (Flex) | same `.g4` file |
| Output | C | C, C++, Java | Java, C#, Python, and more |
| Left recursion | fine | fine | only direct left recursion |
| Note | original Unix tool | GNU version of Yacc | also builds the parse tree for you |

**A Yacc file has three parts separated by `%%`**

```yacc
%{
#include <stdio.h>
int yylex(void);
void yyerror(const char *s) { printf("%s\n", s); }
%}
%token NUM
%left '+' '-'
%left '*' '/'
%%
line : expr '\n'        { printf("%d\n", $1); }
     ;
expr : expr '+' expr    { $$ = $1 + $3; }
     | expr '*' expr    { $$ = $1 * $3; }
     | '(' expr ')'     { $$ = $2; }
     | NUM              { $$ = $1; }
     ;
%%
int main(void) { return yyparse(); }
```

- `$$` = value of the left side. `$1`, `$2`, `$3` = values of the right-side symbols.
- `%left` sets associativity. A line written **later** has **higher** precedence.
- **Default conflict rules:** shift-reduce chooses **shift**, reduce-reduce chooses the rule **written first**.

```
bison -d calc.y      →  calc.tab.c, calc.tab.h
flex calc.l          →  lex.yy.c
gcc calc.tab.c lex.yy.c -o calc
```

**The same idea in ANTLR**

```antlr
grammar Calc;
expr : expr '*' expr
     | expr '+' expr
     | '(' expr ')'
     | INT ;
INT  : [0-9]+ ;
WS   : [ \t\r\n]+ -> skip ;
```

In ANTLR the choice written **first** has higher precedence.

---

# Part 4: Syntax-Directed Translation (Week 11)

## 4.1 Basic idea

**SDT = grammar + semantic actions.** While parsing, we also calculate something: a value, a type, or code.

- **Attribute:** information stored with a grammar symbol, such as `E.val` or `T.type`.
- **SDD (definition):** says *what* to compute. The order is not fixed.
- **Translation scheme:** actions in `{ }` are placed inside the production, so the order *is* fixed.
- **Annotated parse tree:** a parse tree with the attribute values written on it.

**Example grammar with rules**

| Production | Semantic rule |
|---|---|
| S → E `$` | print(E.val) |
| E → E1 + E2 | E.val = E1.val + E2.val |
| E → E1 * E2 | E.val = E1.val * E2.val |
| E → ( E1 ) | E.val = E1.val |
| E → I | E.val = I.val |
| I → I1 digit | I.val = **10 \*** I1.val + digit.lexval |
| I → digit | I.val = digit.lexval |

The rule for `I → I1 digit` uses **10 \***, not 10 +. For 25: `10 * 2 + 5 = 25`.

## 4.2 Solved example: `1 + 2 * 3`

| Production | Action |
|---|---|
| E → E1 + T | E.val = E1.val + T.val |
| E → T | E.val = T.val |
| T → T1 * F | T.val = T1.val * F.val |
| T → F | T.val = F.val |
| F → num | F.val = num.val |

```
                E.val = 1 + 6 = 7
              /         |         \
        E.val = 1       +     T.val = 2 * 3 = 6
            |                /       |       \
        T.val = 1      T.val = 2     *     F.val = 3
            |              |                   |
        F.val = 1      F.val = 2            num = 3
            |              |
         num = 1        num = 2
```

The values move from **bottom to top**.

## 4.3 Synthesized vs inherited attributes

```
        A
       / \
      B   C
```

| Synthesized | Inherited |
|---|---|
| A takes its value from its **children** B, C | B takes its value from its **parent** A |
| | C takes its value from its **parent** A or its **left sibling** B |
| Moves bottom to top | Moves top to bottom, or sideways |
| Example: value of an expression | Example: type in a declaration |

**Inherited example:** `int a, b`

| Production | Rule |
|---|---|
| D → T L | L.in = T.type |
| T → int | T.type = int |
| L → L1 , id | L1.in = L.in; addType(id, L.in) |
| L → id | addType(id, L.in) |

```
              D
            /   \
  T.type = int   L.in = int          (from its left sibling T)
       |        /    |    \
      int   L.in=int ,    b          (from its parent L)
               |
               a
```

The type `int` moves from T to L, then down the list. So both a and b get the type `int`.

## 4.4 S-attributed vs L-attributed

| S-attributed | L-attributed |
|---|---|
| Only synthesized attributes | Synthesized and inherited (from the parent or **left** siblings only) |
| Evaluated bottom-up | Evaluated depth-first, left to right |
| Suits LR parsers | Suits LL parsers |
| Actions at the **right end** of the production | Actions **anywhere** in the right side |

Every S-attributed definition is also L-attributed.

**Example:** for `A → L M`

```
L.i = f(A.i)        inherited from parent         allowed
M.i = g(L.s)        inherited from left sibling   allowed
A.s = h(M.s)        synthesized                   allowed
L.i = k(M.s)        from the RIGHT sibling        NOT L-attributed
```

## 4.5 Dependency graph and acyclic

A **dependency graph** shows which attribute must be computed first. Draw an arrow from `b` to `c` if `c` needs `b`.

- The graph must be **acyclic** (no loops). Then a **topological sort** gives a correct order.
- If there is a cycle, the attributes cannot be evaluated.

```
Cycle:  A.s = B.i   and   B.i = A.s + 1      each one waits for the other
```

S-attributed and L-attributed definitions never have cycles.

## 4.6 Bottom-up evaluation with a stack

An LR parser keeps a **value stack** next to its normal stack. When it reduces, it pops the values, applies the rule, and pushes the result.

Input `1 + 2 * 3`:

| Symbols | Values | Action |
|---|---|---|
| num | 1 | shift |
| E | 1 | reduce F→num, T→F, E→T |
| E + num | 1 + 2 | shift, shift |
| E + T | 1 + 2 | reduce F→num, T→F |
| E + T * num | 1 + 2 * 3 | shift, shift |
| E + T * F | 1 + 2 * 3 | reduce F→num |
| E + T | 1 + 6 | reduce T→T*F, so 2 * 3 = 6 |
| E | 7 | reduce E→E+T, so 1 + 6 = 7 |

## 4.7 Solved example: SDT that prints

| Production | Action |
|---|---|
| S → A S | print 1 |
| S → A B | print 2 |
| A → a | print 3 |
| B → b C | print 4 |
| B → d B | print 5 |
| C → c | print 6 |

Input: `aadbc`

```
            S
         /  |  \
        A   S   1
       / \  | \  \
      a  3  A   B   2
           / \  | \  \
          a  3  d  B  5
                  /|\
                 b C 4
                  / \
                 c   6
```

**Method:** write each action as the last child, then walk the tree **depth-first, left to right**, and write down the numbers.

**Output: `3 3 6 4 5 2 1`**

Because every action is at the right end, top-down and bottom-up parsing give the **same output**.

---

# Part 5: Syntax Trees and Translation Schemes (Week 12)

## 5.1 Concrete vs abstract syntax tree

| Concrete syntax tree (parse tree) | Abstract syntax tree (AST) |
|---|---|
| Shows every grammar rule used | Shows only operators and operands |
| Has non-terminals, brackets, `;` | These are removed |
| Big | Small |
| Result of the grammar | Used by later phases |

**Example:** `id + id * id`

```
Parse tree                      AST

        E                        +
      / | \                     / \
     E  +  T                  id   *
     |    /|\                     / \
     T   T * F                  id   id
     |   |   |
     F   F   id
     |   |
     id  id
```

## 5.2 Building an AST

Two helper functions:

- `mkleaf(id)`: creates a leaf
- `mknode(op, left, right)`: creates an operator node

| Production | Rule |
|---|---|
| E → E1 + T | E.ptr = mknode('+', E1.ptr, T.ptr) |
| E → T | E.ptr = T.ptr |
| T → T1 * F | T.ptr = mknode('*', T1.ptr, F.ptr) |
| T → F | T.ptr = F.ptr |
| F → ( E ) | F.ptr = E.ptr |
| F → id | F.ptr = mkleaf(id) |

For `a + b * c`:

```
p1 = mkleaf(a)
p2 = mkleaf(b)
p3 = mkleaf(c)
p4 = mknode('*', p2, p3)
p5 = mknode('+', p1, p4)        root
```

Brackets do not appear in the AST. They only decide its shape.

**The same in Yacc**

```yacc
%union { struct Node *ptr; char *name; }
%token <name> ID
%type  <ptr>  expr
%left '+'
%left '*'
%%
expr : expr '+' expr   { $$ = mknode('+', $1, $3); }
     | expr '*' expr   { $$ = mknode('*', $1, $3); }
     | '(' expr ')'    { $$ = $2; }
     | ID              { $$ = mkleaf($1); }
     ;
```

## 5.3 Removing left recursion from a translation scheme

LL parsers cannot use left recursion. But when we change the grammar, we must change the **actions** too.

**Formula**

```
Before:  A → A1 Y   { A.a = g(A1.a, Y.y) }
         A → X      { A.a = f(X.x) }

After:   A → X { R.i = f(X.x) } R { A.a = R.s }
         R → Y { R1.i = g(R.i, Y.y) } R1 { R.s = R1.s }
         R → ε { R.s = R.i }
```

- `R.i` (inherited) carries the result **so far**.
- `R.s` (synthesized) carries the **final** result back up.

**Example**

```
Before:  E → E1 + T  { E.val = E1.val + T.val }
         E → E1 - T  { E.val = E1.val - T.val }
         E → T       { E.val = T.val }

After:   E → T { R.i = T.val } R { E.val = R.s }
         R → + T { R1.i = R.i + T.val } R1 { R.s = R1.s }
         R → - T { R1.i = R.i - T.val } R1 { R.s = R1.s }
         R → ε { R.s = R.i }
```

**Run it on `9 - 5 + 2`**

| Step | R.i |
|---|---|
| read 9 | 9 |
| read - 5 | 9 - 5 = 4 |
| read + 2 | 4 + 2 = 6 |
| R → ε, so R.s = 6 | **E.val = 6** |

The answer is still left associative: (9 - 5) + 2.

---

# Part 6: Intermediate Code (Week 13)

## 6.1 Why intermediate code?

```
Source → [Front end] → Intermediate code → [Optimizer] → [Back end] → Target code
```

- Easy to move to a new machine: change only the back end.
- Optimization can be done once for all machines.
- With **m** languages and **n** machines, we need m front ends + n back ends, instead of m × n compilers.

**Common forms:** postfix, syntax tree, DAG, three-address code.

## 6.2 Static vs dynamic checking

| Static checking | Dynamic checking |
|---|---|
| At **compile time** | At **run time** |
| C, C++, C#, Java | Python, PHP, JavaScript |
| Errors found early, faster program | More flexible, slower program |

**Kinds of static checks**

| Check | Example error |
|---|---|
| Type check | `int x = "hi";` |
| Flow of control | `break;` outside a loop |
| Uniqueness | `int a; float a;` |
| Name related | a variable used without being declared |

**Type conversion:** in `float x = 2 + 3.5;` the compiler changes 2 to 2.0. If the compiler does it automatically it is called **coercion**. If the programmer writes it, it is called a **cast**.

## 6.3 One expression in every form

`a = sqrt(b*b - 4*a*c) / (2*a)`

**Syntax tree**

```
            =
          /   \
         a     /
             /   \
          sqrt    *
            |    / \
            -   2   a
          /   \
         *     *
        / \   / \
       b   b *   c
            / \
           4   a
```

**Postfix** (left, right, parent)

```
a b b * 4 a * c * - sqrt 2 a * / =
```

**Three-address code**

```
t1 = b * b
t2 = 4 * a
t3 = t2 * c
t4 = t1 - t3
t5 = sqrt(t4)
t6 = 2 * a
t7 = t5 / t6
a  = t7
```

> Two things people forget: the `*` after `c` in the postfix form, and the last line `a = t7`.

## 6.4 DAG (Directed Acyclic Graph)

A DAG is a syntax tree where **repeated parts are shared**. It helps find common sub-expressions.

**Rule:** before making a node, check if the same node (same operator, same children) already exists. If yes, reuse it.

**Example 1:** `(a + b) + b`. The leaf `b` is used twice but drawn once.

```mermaid
flowchart TD
    P2(("N2 : +")) --> P1(("N1 : +"))
    P2 --> b((b))
    P1 --> a((a))
    P1 --> b
```

**Example 2:** `(a + b) * (a + b + c)`

```
t1 = a + b
t2 = t1 + c
t3 = t1 * t2
```

```mermaid
flowchart TD
    t3(("t3 : *")) --> t1(("t1 : +"))
    t3 --> t2(("t2 : +"))
    t2 --> t1
    t2 --> c((c))
    t1 --> a((a))
    t1 --> b((b))
```

`a + b` is calculated only once.

**Example 3:** a group of statements

```
P = a + b
Q = a - b
R = P * Q
S = P - R
T = S + R
```

```mermaid
flowchart TD
    T(("T : +")) --> S(("S : -"))
    T --> R(("R : *"))
    S --> P(("P : +"))
    S --> R
    R --> P
    R --> Q(("Q : -"))
    P --> a((a))
    P --> b((b))
    Q --> a
    Q --> b
```

**Example 4:** when variables change

```
a = b * c
d = b
e = d * c
b = e
f = b + c
g = d + f
```

| Statement | What happens |
|---|---|
| a = b * c | new node `*` with label a. The leaf is b₀ (the **old** value of b) |
| d = b | add label d to the leaf b₀ |
| e = d * c | d is b₀, so this is the same `*` node. Add label e |
| b = e | b now means the `*` node. Move label b there |
| f = b + c | new node `+` from the `*` node and c |
| g = d + f | new node `+` from b₀ and f |

```mermaid
flowchart TD
    g(("g : +")) --> b0(("b₀ (d)"))
    g --> f(("f : +"))
    f --> m(("a, e, b : *"))
    f --> c((c))
    m --> b0
    m --> c
```

`b * c` is calculated only once, even though the code has two multiplications.

## 6.5 Three-address code (TAC)

Each instruction has **at most one operator** on the right side and at most three addresses.

| Type | Form |
|---|---|
| Binary | `x = y op z` |
| Unary | `x = op y` |
| Copy | `x = y` |
| Jump | `goto L` |
| Conditional jump | `if x < y goto L` |
| Array | `x = a[i]` , `a[i] = x` |
| Pointer | `x = &y` , `x = *y` , `*x = y` |
| Function call | `param x` , `call f, n` |

**if-else**

```
if (a < b) x = 1;          (1) if a < b goto (4)
else       x = 0;          (2) x = 0
                           (3) goto (5)
                           (4) x = 1
                           (5) ...
```

**while loop**

```
while (i < 10)             L1: if i >= 10 goto L2
    i = i + 1;                 t1 = i + 1
                               i = t1
                               goto L1
                           L2: ...
```

## 6.6 Storing TAC: quadruples, triples, indirect triples

Example: `a = b * -c + b * -c`

```
t1 = - c
t2 = b * t1
t3 = - c
t4 = b * t3
t5 = t2 + t4
a  = t5
```

**Quadruples** (4 fields)

| # | op | arg1 | arg2 | result |
|---|---|---|---|---|
| 0 | uminus | c | | t1 |
| 1 | * | b | t1 | t2 |
| 2 | uminus | c | | t3 |
| 3 | * | b | t3 | t4 |
| 4 | + | t2 | t4 | t5 |
| 5 | = | t5 | | a |

**Triples** (3 fields; a number in brackets means "the result of that row")

| # | op | arg1 | arg2 |
|---|---|---|---|
| 0 | uminus | c | |
| 1 | * | b | (0) |
| 2 | uminus | c | |
| 3 | * | b | (2) |
| 4 | + | (1) | (3) |
| 5 | = | a | (4) |

**Indirect triples:** the triples above plus a separate list that gives the order.

| Position | Points to |
|---|---|
| 35 | (0) |
| 36 | (1) |
| 37 | (2) |
| 38 | (3) |
| 39 | (4) |
| 40 | (5) |

| | Quadruples | Triples | Indirect triples |
|---|---|---|---|
| Temporaries | stored by name | not needed | not needed |
| Space | most | least | in between |
| Moving code (optimizing) | easy | **hard**, row numbers change | easy, only reorder the list |

---

# Part 7: Basic Blocks and Optimization (Week 14)

## 7.1 Basic block

A **basic block** is a group of statements that always run **in sequence**: enter only at the first one, leave only at the last one. There is no jump in the middle.

**Rule 1: find the leaders**

1. The **first** statement is a leader.
2. The **target** of any `goto` (conditional or unconditional) is a leader.
3. The statement **right after** any `goto` (conditional or unconditional) is a leader.

**Rule 2: make the blocks.** A block starts at a leader and ends just before the next leader.

> Do not forget rule 3. It is easy to miss, and the blocks will be wrong without it.

**Example 1: no jump.** `a = b + c + d` gives `t1 = b + c`, `t2 = t1 + d`, `a = t2`. One block.

**Example 2: `if A < B then 1 else 0`**

```
(1) if A < B goto (4)       leader (first)
(2) T1 = 0                  leader (after a jump)
(3) goto (5)
(4) T1 = 1                  leader (target, and after a jump)
(5) ...                     leader (target)
```

Blocks: {1}, {2,3}, {4}, {5}

**Example 3: dot product**

```
(1)  PROD = 0
(2)  I = 1
(3)  T2 = addr(A) - 4
(4)  T4 = addr(B) - 4
(5)  T1 = 4 * I
(6)  T3 = T2[T1]
(7)  T5 = T4[T1]
(8)  T6 = T3 * T5
(9)  PROD = PROD + T6
(10) I = I + 1
(11) if I <= 20 goto (5)
```

Leaders: (1) because it is first, (5) because it is a target. So **Block 1 = (1) to (4)** and **Block 2 = (5) to (11)**. Any statement after (11) would start a third block.

## 7.2 Flow graph

Nodes = basic blocks. Draw an edge from B1 to B2 if:

- B1 ends with a jump to B2, **or**
- B2 comes right after B1, and B1 does not end with an unconditional `goto`.

```mermaid
flowchart TD
    B1["<b>Block 1</b><br/>PROD = 0<br/>I = 1<br/>T2 = addr(A) - 4<br/>T4 = addr(B) - 4"] --> B2
    B2["<b>Block 2</b><br/>T1 = 4 * I<br/>T3 = T2[T1]<br/>T5 = T4[T1]<br/>T6 = T3 * T5<br/>PROD = PROD + T6<br/>I = I + 1<br/>if I <= 20 goto Block 2"]
    B2 -- "I <= 20" --> B2
    B2 -- "I > 20" --> X["next code"]
```

The edge from Block 2 back to itself is the **loop**. Always draw it.

## 7.3 Optimization techniques

Optimization must **never change the output** of the program. It should only make it faster or smaller.

| Technique | Before | After |
|---|---|---|
| **Common sub-expression elimination** | `x = a + b` <br> `y = a + b` | `x = a + b` <br> `y = x` |
| **Copy propagation** | `x = y` <br> `z = x + 1` | `x = y` <br> `z = y + 1` |
| **Dead code elimination** | `x = 5` (x never used) | removed |
| **Constant folding** | `x = 2 * 3` | `x = 6` |
| **Code motion** | `while (i < n*2)` | `t = n*2; while (i < t)` |
| **Strength reduction** | `x = y * 2` | `x = y + y` |
| **Algebraic simplification** | `x = x + 0` , `y = y * 1` | removed |

**Careful with common sub-expressions.** You cannot reuse the result if an operand changed in between:

```
x = a + b
a = 10
y = a + b       NOT common, because a has changed
```

**Local** optimization works inside one block. **Global** optimization works across blocks.

### They work together

```
Original            CSE                 Copy propagation     Dead code removal
t1 = 4 * i          t1 = 4 * i          t1 = 4 * i           t1 = 4 * i
t2 = a[t1]          t2 = a[t1]          t2 = a[t1]           t2 = a[t1]
t3 = 4 * i          t3 = t1             t3 = t1              t4 = b[t1]
t4 = b[t3]          t4 = b[t3]          t4 = b[t1]           t5 = t2 * t4
t5 = t2 * t4        t5 = t2 * t4        t5 = t2 * t4
```

### Dead code elimination

Two kinds:

```c
x = a + b;     // dead if x is never used later
return y;
y = y + 1;     // unreachable: never runs after return
```

### Code motion (loop-invariant code)

If a calculation gives the same answer in every round, move it **before** the loop.

```
Before                        After
while (i < 100) {             t = x * y;
    a[i] = x * y;             while (i < 100) {
    i = i + 1;                    a[i] = t;
}                                 i = i + 1;
                              }
```

### Induction variables and strength reduction

An **induction variable** changes by a fixed amount in each round of the loop.

In the dot product, I goes 1, 2, 3... and T1 = 4 * I goes 4, 8, 12... They move together.

1. **Strength reduction:** replace `T1 = 4 * I` by `T1 = T1 + 4`, with T1 = 0 before the loop.
2. **Remove I:** it is now used only in the loop test. `I <= 20` becomes `T1 < 80`.

```
Block 1:  PROD = 0
          T2 = addr(A) - 4
          T4 = addr(B) - 4
          T1 = 0
Block 2:  T1 = T1 + 4
          T3 = T2[T1]
          T5 = T4[T1]
          T6 = T3 * T5
          PROD = PROD + T6
          if T1 < 80 goto Block 2
```

The loop still runs 20 times (T1 = 4, 8, ..., 80). The multiplication `4 * I` is gone, and the loop has 6 statements instead of 7.

---

# Part 8: Code Generation (Week 15)

## 8.1 Job of the code generator

It changes intermediate code into target code. Three main tasks:

1. **Instruction selection:** which machine instructions to use
2. **Register allocation and assignment:** which values stay in registers, and in which ones
3. **Instruction ordering:** in what order to run them

The output must be **correct** first, and then efficient.

## 8.2 The target machine

We use a simple machine with registers R1, R2, ..., Rn.

| Instruction | Meaning |
|---|---|
| `LD R1, x` | R1 = x (load from memory) |
| `ST x, R1` | x = R1 (store to memory) |
| `ADD R1, R2, R3` | R1 = R2 + R3 (also SUB, MUL, DIV) |
| `BR L` | jump to L |
| `BLTZ R1, L` | jump to L if R1 < 0 |

**Instruction cost = 1 + cost of the addressing modes**

| Addressing mode | Example | Extra cost |
|---|---|---|
| Register | `R1` | 0 |
| Indirect register | `*R1` | 0 |
| Memory (absolute) | `x` | 1 |
| Constant (immediate) | `#5` | 1 |
| Indexed | `100(R1)` | 1 |

```
LD  R1, R2          cost 1
LD  R1, x           cost 2
ADD R1, R2, #5      cost 2
ADD R1, R2, R3      cost 1
```

So registers are cheap and memory is expensive.

## 8.3 Instruction selection

One statement can have many translations. Choose the cheapest.

`a = a + 1`

```
LD  R1, a           cost 2
ADD R1, R1, #1      cost 2
ST  a, R1           cost 2       total 6

INC a               cost 2       if the machine has INC
```

Translating one statement at a time also gives useless instructions:

```
a = b + c           LD  R1, b
d = a + e           ADD R1, R1, c
                    ST  a, R1
                    LD  R1, a          useless: a is already in R1
                    ADD R1, R1, e
                    ST  d, R1
```

## 8.4 Register allocation

- **Allocation:** deciding *which* variables will be in registers.
- **Assignment:** deciding *which register* each one gets.
- **Spilling:** when there are not enough registers, move a value to memory.

**Liveness:** a variable is **live** if its current value will be used later. If it is not live, its register can be reused.

Scan the block **backwards**. At `x = y op z`: first mark x as not live, then mark y and z as live.

## 8.5 A simple code generator

It keeps two tables:

- **Register descriptor:** what is in each register now
- **Address descriptor:** where each variable's value is now (register, memory, or both)

**For `x = y op z`:**

1. Use `getReg` to pick registers for x, y and z.
2. If y is not in its register, load it. Do the same for z.
3. Write the instruction `OP Rx, Ry, Rz`.
4. Update both tables.
5. At the end of the block, store the variables that are still needed (live on exit).

**How getReg chooses:**

1. The variable is already in a register: use that one.
2. Otherwise there is an empty register: use it.
3. Otherwise reuse a register whose value is also in memory or is no longer needed.
4. Otherwise **spill**: store a value to memory and take its register.

**Example:** `d = (a - b) + (a - c) + (a - c)`, with 3 registers. Only d is needed at the end.

```
t = a - b
u = a - c
v = t + u
d = v + u
```

| Statement | Code | R1 | R2 | R3 |
|---|---|---|---|---|
| t = a - b | `LD R1, a` <br> `LD R2, b` <br> `SUB R2, R1, R2` | a | t | |
| u = a - c | `LD R3, c` <br> `SUB R1, R1, R3` | u | t | c |
| v = t + u | `ADD R3, R2, R1` | u | t | v |
| d = v + u | `ADD R1, R3, R1` | d | t | v |
| end of block | `ST d, R1` | d | t | v |

**Cost:** 2+2+1 + 2+1 + 1 + 1 + 2 = **12**. If each statement used its own load, load, operate, store (cost 7), the total would be 28.

---

# Part 9: Peephole and Register Allocation (Week 16)

## 9.1 Peephole optimization

Look at a **small window** of target instructions and replace it with something shorter or faster. Repeat, because one change can create another chance.

| Technique | Before | After |
|---|---|---|
| **Redundant load/store** | `ST a, R1` <br> `LD R1, a` | `ST a, R1` |
| **Unreachable code** | `goto L2` <br> `x = 1` (no label) | `goto L2` |
| **Jump to a jump** | `goto L1` ... `L1: goto L2` | `goto L2` ... `L1: goto L2` |
| **Algebraic simplification** | `x = x + 0` , `x = x * 1` | removed |
| **Strength reduction** | `x = y * 8` | `x = y << 3` |
| **Machine idioms** | `ADD R1, R1, #1` | `INC R1` |

> The redundant load can be removed only if the `LD` has **no label**. If another jump can land on it, we cannot be sure that R1 holds a.

## 9.2 Instruction selector generator

Writing an instruction selector by hand for every machine is hard. A **generator** builds it from a list of patterns, the same way Yacc builds a parser from a grammar.

```
machine description (patterns + costs) → [Generator] → instruction selector
```

**How it works (tree rewriting, or "tiling"):**

1. The intermediate code is a tree.
2. Each machine instruction is a small tree pattern with a cost.
3. **Cover** the whole tree with patterns, without overlap, at the lowest total cost.

| Pattern | Instruction | Cost |
|---|---|---|
| reg ← memory x | `LD R, x` | 2 |
| reg ← constant c | `LD R, #c` | 2 |
| reg ← reg + reg | `ADD R, R, R` | 1 |
| reg ← reg + constant | `ADD R, R, #c` | 2 |
| reg ← reg + 1 | `INC R` | 1 |
| memory x ← reg | `ST x, R` | 2 |

**Example:** `x = y + 1`

| Tiling | Code | Cost |
|---|---|---|
| 1 | `LD R1, y` ; `LD R2, #1` ; `ADD R1, R1, R2` ; `ST x, R1` | 7 |
| 2 | `LD R1, y` ; `ADD R1, R1, #1` ; `ST x, R1` | 6 |
| 3 | `LD R1, y` ; `INC R1` ; `ST x, R1` | **5** |

- **Maximal munch:** start at the root and always take the biggest pattern. Simple and fast.
- **Dynamic programming:** find the cheapest cover for each subtree, from the bottom up. Gives the lowest cost. Tools like BURG and Twig use it.

## 9.3 Graph-coloring register allocator

**Idea:** two variables that are live at the same time cannot share a register.

- **Node** = a variable
- **Edge** = the two variables are live at the same time (they *interfere*)
- **Color** = a register

Color the graph with **K** colors (K = number of registers), so that neighbours get different colors.

**Steps**

1. Find the live variables.
2. **Build** the interference graph.
3. **Simplify:** remove a node with fewer than K neighbours and push it on a stack. Repeat.
4. If no such node exists, choose one as a possible **spill**.
5. **Select:** pop the nodes and give each one a color its neighbours do not have.

**Example**

| Statement | Live after it |
|---|---|
| a = x | a |
| b = y | a, b |
| c = a * b | a, b, c |
| d = a + c | b, c, d |
| e = b + d | c, e |
| f = c + e | f |
| return f | |

```mermaid
flowchart LR
    a((a)) --- b((b))
    a --- c((c))
    b --- c
    b --- d((d))
    c --- d
    c --- e((e))
    f((f))
```

**With K = 3:** remove f, e, a, d, b, c (each has fewer than 3 neighbours at that moment). Then pop and color:

| Pop | Colored neighbours | Register |
|---|---|---|
| c | none | R1 |
| b | c = R1 | R2 |
| d | b = R2, c = R1 | R3 |
| a | b = R2, c = R1 | R3 |
| e | c = R1 | R2 |
| f | none | R1 |

a and d share R3, because they are never live at the same time. Six variables fit in three registers:

```
LD  R3, x
LD  R2, y
MUL R1, R3, R2
ADD R3, R3, R1
ADD R2, R2, R3
ADD R1, R1, R2
```

**With K = 2:** a, b and c are all connected to each other (a triangle), so 2 colors are not enough. One variable must be **spilled** to memory. If we spill c, the remaining graph can be colored with 2 colors (the load and store for c add a few short-lived temporaries, so we build the graph again and check).

**Which one to spill?** Prefer a variable that is used rarely, is not used inside loops, and has many neighbours.

---

# Part 10: Quick Revision

## 10.1 Must-remember list

| Topic | Remember |
|---|---|
| followpos | only concatenation and star create it |
| Final state (direct method) | any state containing the position of `#` |
| Minimization | same group on **all** inputs |
| Viable prefix | never goes past the handle |
| Left recursion | `A → Aα \| β` becomes `A → βA'`, `A' → αA' \| ε` |
| FOLLOW | never has ε; the start symbol always has `$` |
| LL(1) | no cell with two entries |
| SLR vs CLR vs LALR | FOLLOW vs exact lookahead vs merged states |
| Power | LR(0) < SLR < LALR < CLR |
| LALR merging | may create reduce-reduce, never shift-reduce |
| Yacc conflicts | shift wins; otherwise the first rule wins |
| S-attributed | only synthesized, bottom-up |
| L-attributed | parent or **left** siblings only |
| DAG | same operator + same children = same node |
| Triples | hard to reorder; indirect triples fix this |
| Leaders | first, target of a jump, after a jump |
| Instruction cost | 1 + addressing costs |
| Graph coloring | K = registers; not colorable = spill |

## 10.2 Common differences asked in exams

| Question | Short answer |
|---|---|
| Top-down vs bottom-up | root to leaves vs leaves to root |
| Left recursion vs left factoring | infinite loop vs cannot choose |
| Parse tree vs AST | all grammar details vs only operators and operands |
| AST vs DAG | repeats nodes vs shares nodes |
| Synthesized vs inherited | from children vs from parent or siblings |
| Static vs dynamic checking | compile time vs run time |
| Quadruple vs triple | 4 fields with result vs 3 fields with row numbers |
| Allocation vs assignment | which variables vs which register |

## 10.3 Practice questions (with short answers)

**Q1.** Remove left recursion: `A → A b | A c | d`

<details><summary>Answer</summary>

`A → d A'` , `A' → b A' | c A' | ε`

</details>

**Q2.** Find FIRST and FOLLOW: `S → A B`, `A → a | ε`, `B → b`

<details><summary>Answer</summary>

FIRST(A) = {a, ε}, FIRST(B) = {b}, FIRST(S) = {a, b}

FOLLOW(S) = {`$`}, FOLLOW(A) = {b}, FOLLOW(B) = {`$`}

</details>

**Q3.** Is `S → a S | a` LL(1)?

<details><summary>Answer</summary>

No. Both choices start with `a`. After left factoring it is LL(1): `S → a S'` , `S' → S | ε`

</details>

**Q4.** Write the TAC for `x = (a + b) * (c - d)`.

<details><summary>Answer</summary>

```
t1 = a + b
t2 = c - d
t3 = t1 * t2
x  = t3
```

</details>

**Q5.** Find the basic blocks:

```
(1) i = 0
(2) if i >= 5 goto (6)
(3) s = s + i
(4) i = i + 1
(5) goto (2)
(6) print s
```

<details><summary>Answer</summary>

Leaders: 1 (first), 2 (target), 3 (after a jump), 6 (target, and after a jump).

Blocks: B1 = {1}, B2 = {2}, B3 = {3, 4, 5}, B4 = {6}

Edges: B1→B2, B2→B3, B2→B4, B3→B2

</details>

**Q6.** Optimize:

```
a = 2 * 4
b = a
c = b + x
```

Only `c` is needed at the end.

<details><summary>Answer</summary>

Constant folding gives `a = 8`. Copy and constant propagation give `c = 8 + x`. Now a and b are dead, so only `c = 8 + x` remains.

</details>
