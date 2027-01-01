# FQML-NIDS — Phase 2: the security part

**Proposer:** Sheghaf · **Approval:** all four members · **Written:** Fri 1 Jan 2027, from the team
agreement on 31 Dec 2026 – 1 Jan 2027.

This page records the security part of Phase 2: who attacks what, who defends what, the fixes to the
post-quantum channel, and the security self-test tool. It is **extra work on top of the committed Phase 2
deliverables and removes nothing from them**. Like `docs/SCOPE.md`, it is a proposal until all four members
approve this pull request, which ratifies the split agreed on WhatsApp.

The security part of the project has three pieces: the post-quantum channel, attacks on that channel, and
attacks on the intrusion detector (IDS). Each of the three security members owns one attacker.

## 1. Three attackers

| Attacker | Who | Attacks | Defends |
|---|---|---|---|
| **On the network** (today, or later with a quantum computer) | Sheghaf | stolen key (block a hacked site and re-key); connection flood (extra) | the post-quantum channel: its ProVerif proof, the TLS 1.3 comparison, "record now, decrypt later", and the channel cost |
| **A malicious site** inside the federation | Kareem | label flipping; hiding Web and Mirai attacks; 20% malicious sites | coordinate-wise median and trimmed mean |
| **Evading the detector** | Ganna | changes its own attack traffic (e.g. larger packets, slower sending) until the IDS misses it | optional: training the detector on the changed traffic |

The 14 man-in-the-middle attacks on the live channel (`experiments/e7_link_attacks.py`, lifted to real
federated messages) are run by **Ganna**, because Sheghaf builds most of the channel and an independent
attacker makes the result stronger. Sheghaf builds the channel and the tool that runs these 14 attacks
(section 3).

**Roles outside the attacker split.** Sheghaf owns `fqml/pq` and Chapter 6. Kareem owns the attack runs,
the threat model and Chapter 5. Ganna keeps the three data checks, Chapters 2, 3 and 7, and the rebuild-guide
test. The demo is Kareem and Sheghaf; Sheghaf is the backup presenter for the demo. Slides 13–14: whoever
runs an attack presents it, so Ganna presents the 14 network attacks and Sheghaf the channel and the stolen
key.

## 2. Five fixes to the channel (found on a local copy)

Sheghaf found five weak points by attacking a local copy of the channel. None lets anyone read the models.
The member who fixes a point does not test it; the other attacks the fix.

| # | Weak point | Fixes | Attacks |
|---|---|---|---|
| 1 | A man in the middle can forge a "connection closed" or an error frame, and the site shows the attacker's text as if it came from the server | Sheghaf | Ganna |
| 2 | A signed model envelope does not bind to its training run, so a stored model from an old run passes as one from a new run (the E7 runner guards this with a run token; the channel does not) | Sheghaf | Ganna |
| 3 | A site removed from the trust store keeps working on an already-open link (revocation is checked only at the handshake) | Sheghaf (with the stolen-key task) | Ganna |
| 4 | A hacked site with a valid key can send malformed messages that raise unhandled errors, and NaN weights that pass through | Ganna | Sheghaf |
| 5 | The handshake refusal tells a stranger whether a site name is registered (it separates "unknown site" from "signature invalid") | Ganna | Sheghaf |

The five fixes change no handshake field, so the TLS comparison and the channel cost stay valid. They come
**before** the 14 attacks run on real messages, so the cost and the attacks are measured once, on the fixed
channel.

## 3. The security self-test tool (Sheghaf)

One tool that runs our own attacks against our own running system and reports, for each attack, whether it
was handled as expected. We run it whenever we want to confirm the security is still sound, and it is what we
use to show that the security work on this system is real.

**What it runs, on the two planes of the lab.**

1. **Channel plane (FL-LAN, 10.20.0.0/24):** Ganna's 14 link attacks, lifted from an in-process relay to a
   live man-in-the-middle between a site and the server. Each must be rejected with its named `SecurityError`.
2. **IDS plane (Plant-LAN, 10.10.0.0/24):** the demo-lab attacks (`demo/lab/attacker/attacks.py`: DoS, Recon,
   BruteForce, ModbusWrite) and Ganna's evasion traffic, against the live detector. Each reported as detected
   or missed at the 1% and 0.1% false-alarm thresholds.

**Output.** One report per run: attack, plane, expected outcome, actual outcome, pass or fail. The run fails
if any attack differs from its pre-written expected outcome, so it doubles as a regression check.

**What it is not.** An orchestrator, not a new set of attacks: it calls each member's attacks, which they
still own. It changes nobody's tasks, and it never fabricates a result — a blocked attack is reported
blocked, a weakness is reported and fixed.

**Owner.** Sheghaf: the harness, and lifting the channel attacks to the live lab. It builds on
`experiments/e7_link_attacks.py` (Sheghaf) and the demo lab (Kareem, Nouran).

**Lab environment — open.** Whether to extend the existing Docker `demo/lab` with the FL-LAN side or to use
EVE-NG, and whether to bring the demo lab into scope for this (it is listed as out in `docs/SCOPE.md`), is
decided with the team before the 19–27 Jan integration. `docs/SCOPE.md` is not changed for this here.

## 4. Order and dates

1. **First:** Ganna's three data checks, because Gate 2 needs them.
2. **3–13 Jan:** exams, no tasks.
3. **14–19 Jan:** each member finishes their main part; the five fixes; the 14 attacks lifted to the live lab.
4. **19–27 Jan:** stand up the FL-LAN side of the lab, integrate the self-test tool, rehearse the demo.
5. **After the 27 Jan discussion:** Ganna runs evasion; the channel v2 hardening (section 5).

**Evasion runs only after its pre-registration (#133) is approved by all four and merged.** No security run
reports a number into a chapter, slide or the GP-I report before the Gate 1 sign-off is recorded in
`docs/DECISIONS.md` and `CONTEXT.md`.

## 5. Channel v2 — stretch (after the discussion)

Left until after the 27 Jan discussion, because each item changes the protocol and would mean redoing the
proof, the TLS comparison and the cost: hybrid signatures (ML-DSA with Ed25519, matching the hybrid key
exchange); a fresh session key every round; site names hidden in the handshake; encrypted key files on each
machine; a fuzzer that sends random and malformed messages to the server.

## 6. Scope alignment

Evasion was out of scope in `docs/THREAT_MODEL.md`. This change moves it into scope as the evading attacker,
pending its pre-registration (#133), and `docs/SCOPE.md` lists evasion and the self-test tool as approved
Phase 2 security tasks. The 14 link attacks move from Sheghaf to Ganna in both documents.
