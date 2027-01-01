# Phase 2 plan, version 2: changes since 24 Dec

The plan (`FQML-NIDS_Phase2_Plan_v2.pdf`) shows the status of 24 Dec 2026. This note lists what has changed since then,
as of Fri 1 Jan 2027. Where the two differ, this note counts. All four members approved the plan in #121 (merged 31 Dec).

| Part of the plan | In the plan | Now |
|---|---|---|
| Attack runs (#117, Kareem) | Repeated on 27 Dec, about 4 hours | Repeated from Wed 30 Dec. Splits: IID, Dirichlet α = 0.5, sites, and sites with whole attack families. The two classical models take about 9 to 11 hours; the quantum model (protocol A only) ends around 5 Jan. This settles point 2 of section 10 |
| Learning-rate test (#120, Kareem) | Starts 29 Dec, 180 runs | Approved by all four (#120, 30 Dec). Its runs are going on the workstation. A question about entanglement follows it (90 runs, 270 in total). The result is still read on 14 Jan |
| Runs before Gate 1 | Not settled | Settled in #122 (all four, 30 Dec): the work listed in `SCOPE.md` may run. Results stay internal until the sign-off |
| Final E0 tables | Nouran, 28 Dec | Done: Sheghaf built them (#127, 29 Dec). #73 was checked against them and merged on 31 Dec |
| Membership inference (Nouran) | Moved to Phase 3 | Stage 1 (audit and loss attack, rules in #116) is an optional extra after the sign-off. The rest stays in Phase 3. Gate 2 does not need it |
| IBM run (Nouran, Kareem) | Extra | Still an extra. If it is not ready by 16 Jan, it gets a date in Phase 3, because `SCOPE.md` lists one hardware run in the minimum thesis |
| Gate 1 | Wed 30 Dec | Planned for Thu 31 Dec. The E0 report is final (#73); the sign-off itself is not recorded yet |
| Feature check between the datasets (Ganna) | Verdict per feature | Its limits are approved by all four (#132, 1 Jan). The check runs once, with these limits |
| Evasion (Ganna) | Not in the plan | Added as an extra (#133 holds the rules): after the Gate 1 sign-off only, and Gate 2 does not need it. The start date is still open in #133 |
| "Decrypt later" and TLS comparison (Sheghaf) | 29 and 30 Dec | Both done and approved in #123, which waits for the sign-off. The comparison has 200 repeats on a laptop, and its handshake sizes replace the 20,658 bytes of the plan's table, which came from one test |
| Formal proof, part 1, and cost and attacks on real messages (Sheghaf) | Thu 31 Dec | Fri 1 Jan, in pull requests of their own |
| Pull requests | #93, #107, #110, #111, #112, #114, #116 and the S6 results still open | All merged (S6 is #118) |

**Still open from section 10:** the tasks that moved to Nouran and Kareem (point 1), and the paper with its first author
(point 3). The answers are added here once the team has given them.
