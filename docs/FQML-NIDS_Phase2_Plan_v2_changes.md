# Phase 2 plan, version 2: changes since 24 Dec

The plan (`FQML-NIDS_Phase2_Plan_v2.pdf`) shows the status of 24 Dec 2026. This note lists what has changed since then,
as of Fri 1 Jan 2027. Where the two differ, this note counts. Like the plan, it is a proposal until all four members approve
it (#121).

| Part of the plan | In the plan | Now |
|---|---|---|
| Attack runs (#117, Kareem) | Repeated on 27 Dec, about 4 hours | Repeated from Wed 30 Dec. Splits: IID, Dirichlet α = 0.5, sites, and sites with whole attack families. The two classical models take about 9 to 11 hours; the quantum model (protocol A only) ends around 5 Jan. This settles point 2 of section 10 |
| Learning-rate test (#120, Kareem) | Starts 29 Dec, 180 runs | Starts by Thu 31 Dec, once all four have approved #120. A question about entanglement follows it (90 runs, 270 in total). The result is still read on 14 Jan |
| Runs before Gate 1 | Not settled | Being decided in #122, which needs all four approvals. Results stay internal until the sign-off |
| Final E0 tables | Nouran, 28 Dec | Sheghaf builds them on the workstation and commits them with `results_log.csv`. Nouran and Kareem check #73 against them |
| Membership inference (Nouran) | Moved to Phase 3 | Stage 1 (audit and loss attack, rules in #116) is an optional extra after the sign-off. The rest stays in Phase 3. Gate 2 does not need it |
| IBM run (Nouran, Kareem) | Extra | Still an extra. If it is not ready by 16 Jan, it gets a date in Phase 3, because `SCOPE.md` lists one hardware run in the minimum thesis |
| Gate 1 | Wed 30 Dec | Sign-off still planned for Wed 30 Dec |
| Pull requests | #93, #107, #110, #111, #112, #114, #116 and the S6 results still open | All merged (S6 is #118) |
| Security part of Phase 2 | Not in the plan | Roles, the five channel fixes, the security self-test tool and evasion are in `docs/PHASE2_SECURITY.md`; `SCOPE.md` and the threat model are aligned for evasion. Ganna runs the 14 link attacks; Sheghaf builds the channel and the self-test tool |

**Still open from section 10:** the tasks that moved to Nouran and Kareem (point 1), and the paper with its first author
(point 3). The answers are added here once the team has given them.
